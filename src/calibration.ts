import { createRobotTools, createStationConnection } from "hebbian-rua";
import type { MemoryDb } from "./db.js";
import type { MetaSam31Client } from "./sam31.js";
import type { AffineTransform, CalibrationPoint } from "./types.js";

/**
 * Fits a 2D affine mapping from normalized overhead image coordinates (u, v) in [0..1]
 * to station world coordinates (xMm, yMm) via ordinary least squares:
 *   xMm = a00 * u + a01 * v + tx
 *   yMm = a10 * u + a11 * v + ty
 * Requires at least 3 non-collinear points.
 */
export function fitAffineTransform(
  points: readonly CalibrationPoint[],
  now = Date.now(),
  calibrationMode?: "tcp_grasp" | "gripper_pcb",
): AffineTransform | null {
  if (points.length < 3) return null;

  // Build normal equations A^T A * coeffs = A^T b where each row of A is [u, v, 1]
  let sUU = 0;
  let sUV = 0;
  let sU1 = 0;
  let sVV = 0;
  let sV1 = 0;
  const s11 = points.length;

  let bXU = 0;
  let bXV = 0;
  let bX1 = 0;
  let bYU = 0;
  let bYV = 0;
  let bY1 = 0;

  for (const pt of points) {
    sUU += pt.u * pt.u;
    sUV += pt.u * pt.v;
    sU1 += pt.u;
    sVV += pt.v * pt.v;
    sV1 += pt.v;

    bXU += pt.u * pt.xMm;
    bXV += pt.v * pt.xMm;
    bX1 += pt.xMm;

    bYU += pt.u * pt.yMm;
    bYV += pt.v * pt.yMm;
    bY1 += pt.yMm;
  }

  const matrix: [
    [number, number, number],
    [number, number, number],
    [number, number, number],
  ] = [
    [sUU, sUV, sU1],
    [sUV, sVV, sV1],
    [sU1, sV1, s11],
  ];

  const xSol = solve3x3(matrix, [bXU, bXV, bX1]);
  const ySol = solve3x3(matrix, [bYU, bYV, bY1]);
  if (!xSol || !ySol) return null;

  const [a00, a01, tx] = xSol;
  const [a10, a11, ty] = ySol;

  // With 4+ points, also fit an exact 2D planar homography (handles angled-camera perspective cleanly)
  const homography = points.length >= 4 ? solveHomography(points) : null;

  let sqErrorSum = 0;
  for (const pt of points) {
    const [predX, predY] = homography
      ? applyHomography(homography, pt.u, pt.v)
      : [a00 * pt.u + a01 * pt.v + tx, a10 * pt.u + a11 * pt.v + ty];
    const dx = predX - pt.xMm;
    const dy = predY - pt.yMm;
    sqErrorSum += dx * dx + dy * dy;
  }
  const rmseMm = Math.round(Math.sqrt(sqErrorSum / points.length) * 10) / 10;

  return {
    a00,
    a01,
    tx,
    a10,
    a11,
    ty,
    homography,
    sampleCount: points.length,
    rmseMm,
    ...(calibrationMode === undefined ? {} : { calibrationMode }),
    updatedAt: now,
  };
}

export function pixelToWorldMm(
  transform: AffineTransform,
  u: number,
  v: number,
): [number, number] {
  if (transform.homography) {
    const [xMm, yMm] = applyHomography(transform.homography, u, v);
    return [round1(xMm), round1(yMm)];
  }
  const xMm = transform.a00 * u + transform.a01 * v + transform.tx;
  const yMm = transform.a10 * u + transform.a11 * v + transform.ty;
  return [round1(xMm), round1(yMm)];
}

export function pixelDeltaToWorldMm(
  transform: AffineTransform,
  du: number,
  dv: number,
  referenceUv?: [number, number],
): { dxMm: number; dyMm: number } {
  if (transform.homography && referenceUv) {
    const [x0, y0] = applyHomography(
      transform.homography,
      referenceUv[0],
      referenceUv[1],
    );
    const [x1, y1] = applyHomography(
      transform.homography,
      referenceUv[0] + du,
      referenceUv[1] + dv,
    );
    return { dxMm: round1(x1 - x0), dyMm: round1(y1 - y0) };
  }
  return {
    dxMm: round1(transform.a00 * du + transform.a01 * dv),
    dyMm: round1(transform.a10 * du + transform.a11 * dv),
  };
}

type Homography8 = [
  number,
  number,
  number,
  number,
  number,
  number,
  number,
  number,
];

function applyHomography(h: Homography8, u: number, v: number): [number, number] {
  const denom = h[6] * u + h[7] * v + 1;
  const safeDenom = Math.abs(denom) < 1e-8 ? 1e-8 : denom;
  return [
    (h[0] * u + h[1] * v + h[2]) / safeDenom,
    (h[3] * u + h[4] * v + h[5]) / safeDenom,
  ];
}

/**
 * Solves 2D planar homography via least-squares normal equations (A^T A h = A^T b)
 * with h8 = 1:
 *   u*h0 + v*h1 + h2 - u*X*h6 - v*X*h7 = X
 *   u*h3 + v*h4 + h5 - u*Y*h6 - v*Y*h7 = Y
 */
function solveHomography(
  points: readonly CalibrationPoint[],
): Homography8 | null {
  const ata: number[][] = Array.from({ length: 8 }, () =>
    Array<number>(8).fill(0),
  );
  const atb: number[] = Array<number>(8).fill(0);

  for (const pt of points) {
    const rows: Array<{ a: number[]; b: number }> = [
      { a: [pt.u, pt.v, 1, 0, 0, 0, -pt.u * pt.xMm, -pt.v * pt.xMm], b: pt.xMm },
      { a: [0, 0, 0, pt.u, pt.v, 1, -pt.u * pt.yMm, -pt.v * pt.yMm], b: pt.yMm },
    ];
    for (const { a, b } of rows) {
      for (let i = 0; i < 8; i += 1) {
        const ai = a[i]!;
        atb[i] = atb[i]! + ai * b;
        const rowI = ata[i]!;
        for (let j = 0; j < 8; j += 1) {
          rowI[j] = rowI[j]! + ai * a[j]!;
        }
      }
    }
  }

  const sol = solveNxN(ata, atb);
  if (!sol || sol.length !== 8) return null;
  // Sanity-check denominators at all points so no degenerate projection slips through
  const h: Homography8 = [
    sol[0]!,
    sol[1]!,
    sol[2]!,
    sol[3]!,
    sol[4]!,
    sol[5]!,
    sol[6]!,
    sol[7]!,
  ];
  for (const pt of points) {
    if (Math.abs(h[6] * pt.u + h[7] * pt.v + 1) < 1e-4) return null;
  }
  return h;
}

function solveNxN(matrix: number[][], rhs: number[]): number[] | null {
  const n = rhs.length;
  const aug = matrix.map((row, i) => [...row, rhs[i]!]);

  for (let col = 0; col < n; col += 1) {
    let pivotRow = col;
    let pivotAbs = Math.abs(aug[col]?.[col] ?? 0);
    for (let row = col + 1; row < n; row += 1) {
      const candidate = Math.abs(aug[row]?.[col] ?? 0);
      if (candidate > pivotAbs) {
        pivotAbs = candidate;
        pivotRow = row;
      }
    }
    if (pivotAbs < 1e-10) return null;
    if (pivotRow !== col) {
      const tmp = aug[col]!;
      aug[col] = aug[pivotRow]!;
      aug[pivotRow] = tmp;
    }

    const pivot = aug[col]![col]!;
    for (let row = col + 1; row < n; row += 1) {
      const factor = aug[row]![col]! / pivot;
      for (let k = col; k <= n; k += 1) {
        aug[row]![k] = aug[row]![k]! - factor * aug[col]![k]!;
      }
    }
  }

  const x = Array<number>(n).fill(0);
  for (let row = n - 1; row >= 0; row -= 1) {
    let sum = aug[row]![n]!;
    for (let col = row + 1; col < n; col += 1) {
      sum -= aug[row]![col]! * x[col]!;
    }
    const val = sum / aug[row]![row]!;
    if (!Number.isFinite(val)) return null;
    x[row] = val;
  }
  return x;
}

function solve3x3(
  m: readonly [
    readonly [number, number, number],
    readonly [number, number, number],
    readonly [number, number, number],
  ],
  rhs: readonly [number, number, number],
): [number, number, number] | null {
  // Gaussian elimination with partial pivoting
  const aug: number[][] = [
    [m[0][0], m[0][1], m[0][2], rhs[0]],
    [m[1][0], m[1][1], m[1][2], rhs[1]],
    [m[2][0], m[2][1], m[2][2], rhs[2]],
  ];

  for (let col = 0; col < 3; col += 1) {
    let pivotRow = col;
    let pivotAbs = Math.abs(aug[col]?.[col] ?? 0);
    for (let row = col + 1; row < 3; row += 1) {
      const candidate = Math.abs(aug[row]?.[col] ?? 0);
      if (candidate > pivotAbs) {
        pivotAbs = candidate;
        pivotRow = row;
      }
    }
    if (pivotAbs < 1e-10) return null;
    if (pivotRow !== col) {
      const tmp = aug[col]!;
      aug[col] = aug[pivotRow]!;
      aug[pivotRow] = tmp;
    }

    const pivot = aug[col]![col]!;
    for (let row = col + 1; row < 3; row += 1) {
      const factor = aug[row]![col]! / pivot;
      for (let k = col; k < 4; k += 1) {
        aug[row]![k] = aug[row]![k]! - factor * aug[col]![k]!;
      }
    }
  }

  const x2 = aug[2]![3]! / aug[2]![2]!;
  const x1 = (aug[1]![3]! - aug[1]![2]! * x2) / aug[1]![1]!;
  const x0 = (aug[0]![3]! - aug[0]![1]! * x1 - aug[0]![2]! * x2) / aug[0]![0]!;
  if (!Number.isFinite(x0) || !Number.isFinite(x1) || !Number.isFinite(x2)) {
    return null;
  }
  return [x0, x1, x2];
}

function round1(value: number): number {
  return Math.round(value * 10) / 10;
}

export interface AutoCalibrateOptions {
  stationUrl: string;
  arm?: string;
  overheadCamera: string;
  samClient: MetaSam31Client;
  db: MemoryDb;
  gripperPrompt?: string;
  /** Safe reachable poses [xMm, yMm, zMm] spanning the workspace. */
  posesMm?: Array<[number, number, number]>;
  jawYawDegrees?: number;
  log?: (message: string) => void;
}

export interface AutoCalibrateResult {
  rigFingerprint: string;
  collectedPoints: CalibrationPoint[];
  transform: AffineTransform | null;
}

/**
 * Automatic 4-point overhead pixel -> robot (X, Y) mm calibration.
 * Moves the arm to 4 reachable poses at constant Z, snaps the overhead camera,
 * asks Meta SAM 3.1 to locate the robot gripper, and fits the 2D affine mapping.
 */
export async function autoCalibrateOverhead(
  options: AutoCalibrateOptions,
): Promise<AutoCalibrateResult> {
  const log = options.log ?? ((msg: string) => console.log(msg));
  const gripperPrompt = options.gripperPrompt ?? "robot gripper";
  const jawYawDegrees = options.jawYawDegrees ?? 90;
  const posesMm: Array<[number, number, number]> = options.posesMm ?? [
    [175, -45, 55],
    [235, -45, 55],
    [235, 45, 55],
    [175, 45, 55],
  ];

  const connection = createStationConnection(options.stationUrl, "agent");
  connection.start();

  try {
    const state = await connection.state();
    const arm = options.arm ?? state.arms[0]?.arm;
    if (!arm) throw new Error("No arm reported by station");

    const rigFingerprint = options.db.computeRigFingerprint({
      profile: state.robot ?? "so101",
      arm,
      overheadCamera: options.overheadCamera,
    });

    const lease = await connection.acquireLease("overhead-sam-calibration", {
      requiredCameras: [options.overheadCamera],
      onInterruption: "return_lease",
    });

    const robot = createRobotTools({
      connection,
      lease,
      arm,
      cameras: [options.overheadCamera],
      optionalCameras: [],
    });

    const collectedPoints: CalibrationPoint[] = [];
    try {
      for (const [index, [xMm, yMm, zMm]] of posesMm.entries()) {
        log(
          `[calibrate ${index + 1}/${posesMm.length}] moving ${arm} to [${xMm}, ${yMm}, ${zMm}] mm...`,
        );
        const beforeObs = await robot.observeWhenReady({
          note: `calibration step ${index + 1}`,
        });
        await robot.execute(
          [
            {
              id: `cal_${index + 1}`,
              name: "action_sequence",
              arguments: {
                steps: [
                  {
                    goal: {
                      position_mm: [xMm, yMm, zMm],
                      orientation: {
                        approach: "down",
                        jaw_yaw_degrees: jawYawDegrees,
                      },
                    },
                  },
                ],
              },
            },
          ],
          beforeObs.revisions,
        );

        const afterObs = await robot.observeWhenReady({
          note: `calibration capture ${index + 1}`,
        });
        const armSnap = afterObs.data.arms.find((item) => item.arm === arm);
        const achievedPos = armSnap?.tool?.position;
        const actualXMm =
          achievedPos?.[0] !== undefined ? achievedPos[0] * 1000 : xMm;
        const actualYMm =
          achievedPos?.[1] !== undefined ? achievedPos[1] * 1000 : yMm;
        const actualZMm =
          achievedPos?.[2] !== undefined ? achievedPos[2] * 1000 : zMm;

        const jpeg = afterObs.cameras[options.overheadCamera];
        if (!jpeg) {
          log(
            `[calibrate ${index + 1}] failed to capture camera "${options.overheadCamera}", skipping`,
          );
          continue;
        }

        const seg = await options.samClient.segment({
          prompt: gripperPrompt,
          jpeg,
          minConfidence: 0.3,
        });
        const best = seg.detections[0];
        if (!best) {
          log(
            `[calibrate ${index + 1}] SAM 3.1 found no "${gripperPrompt}" (${seg.latencyMs}ms), skipping`,
          );
          continue;
        }

        const point: CalibrationPoint = {
          u: best.centroidNorm[0],
          v: best.centroidNorm[1],
          xMm: round1(actualXMm),
          yMm: round1(actualYMm),
          zMm: round1(actualZMm),
          source: "auto_calibrate",
          createdAt: Date.now(),
        };
        collectedPoints.push(point);
        options.db.addCalibrationPoint(rigFingerprint, point);
        log(
          `[calibrate ${index + 1}] matched pixel=(${point.u.toFixed(3)}, ${point.v.toFixed(3)}) <-> world=[${point.xMm}, ${point.yMm}] mm (conf=${best.confidence?.toFixed(2) ?? "?"}, ${seg.latencyMs}ms)`,
        );
      }
    } finally {
      robot.close();
      await lease.return();
    }

    const allPoints = options.db.getCalibrationPoints(rigFingerprint);
    const transform = fitAffineTransform(allPoints, Date.now(), "gripper_pcb");
    if (transform) {
      options.db.saveCalibration(rigFingerprint, transform);
      log(
        `[calibrate] saved overhead affine transform (${transform.sampleCount} pts, RMSE=${transform.rmseMm} mm)`,
      );
    } else {
      log(
        `[calibrate] need at least 3 non-collinear points to fit transform (have ${allPoints.length})`,
      );
    }

    return { rigFingerprint, collectedPoints, transform };
  } finally {
    connection.close();
  }
}

export interface AutoCalibrateBlockOptions {
  stationUrl: string;
  arm?: string;
  overheadCamera: string;
  samClient: MetaSam31Client;
  db: MemoryDb;
  blockPrompt?: string;
  /** If true, skips the 4-second handoff pause and assumes the gripper already holds the block. */
  alreadyHolding?: boolean;
  /** 4 tabletop spots [xMm, yMm, zMm] inside comfortable reach (no gravity droop). */
  posesMm?: Array<[number, number, number]>;
  jawYawDegrees?: number;
  log?: (message: string) => void;
}

/**
 * Zero-parallax 4-point tabletop calibration using the actual wooden block at tabletop height (Z=4mm).
 * Fits an exact 2D planar homography for angled front/overhead cameras, then releases the block
 * and returns to default start pose [200, 0, 75]mm.
 */
export async function autoCalibrateWithBlock(
  options: AutoCalibrateBlockOptions,
): Promise<AutoCalibrateResult> {
  const log = options.log ?? ((msg: string) => console.log(msg));
  const blockPrompt = options.blockPrompt ?? "wooden block";
  const jawYawDegrees = options.jawYawDegrees ?? 90;
  const posesMm: Array<[number, number, number]> = options.posesMm ?? [
    [175, -45, 4],
    [245, -45, 4],
    [245, 45, 4],
    [175, 45, 4],
  ];

  const connection = createStationConnection(options.stationUrl, "agent");
  connection.start();

  try {
    const state = await connection.state();
    const arm = options.arm ?? state.arms[0]?.arm;
    if (!arm) throw new Error("No arm reported by station");

    const rigFingerprint = options.db.computeRigFingerprint({
      profile: state.robot ?? "so101",
      arm,
      overheadCamera: options.overheadCamera,
    });

    const lease = await connection.acquireLease("block-tabletop-calibration", {
      requiredCameras: [options.overheadCamera],
      onInterruption: "return_lease",
    });

    const robot = createRobotTools({
      connection,
      lease,
      arm,
      cameras: [options.overheadCamera],
      optionalCameras: [],
    });

    const collectedPoints: CalibrationPoint[] = [];
    try {
      if (!options.alreadyHolding) {
        const obs0 = await robot.observeWhenReady({ note: "handoff" });
        log(
          "[calibrate-block] moving to [200, 0, 55]mm with open jaws — place the wooden block between the fingers (closing in 4s)...",
        );
        await robot.execute(
          [
            {
              id: "cal_handoff",
              name: "action_sequence",
              arguments: {
                steps: [
                  {
                    goal: {
                      position_mm: [200, 0, 55],
                      orientation: {
                        approach: "down",
                        jaw_yaw_degrees: jawYawDegrees,
                      },
                    },
                    gripper_opening: 0.85,
                    max_joint_speed_degrees_per_second: 70,
                  },
                ],
              },
            },
          ],
          obs0.revisions,
        );
        await new Promise((r) => setTimeout(r, 4000));
        const obsClose = await robot.observeWhenReady({ note: "close" });
        log("[calibrate-block] closing jaws onto wooden block...");
        await robot.execute(
          [
            {
              id: "cal_close",
              name: "action_sequence",
              arguments: {
                steps: [
                  {
                    gripper_opening: 0.05,
                    max_joint_speed_degrees_per_second: 45,
                  },
                ],
              },
            },
          ],
          obsClose.revisions,
        );
      }

      // Clear any previous skewed calibration points before recording the 4 clean tabletop points
      options.db.clearCalibration(rigFingerprint);

      for (const [index, [xMm, yMm, zMm]] of posesMm.entries()) {
        log(
          `[calibrate-block ${index + 1}/${posesMm.length}] moving block to tabletop [${xMm}, ${yMm}, ${zMm}]mm...`,
        );
        const beforeObs = await robot.observeWhenReady({
          note: `block cal ${index + 1}`,
        });
        await robot.execute(
          [
            {
              id: `cal_blk_${index + 1}`,
              name: "action_sequence",
              arguments: {
                steps: [
                  {
                    goal: {
                      position_mm: [xMm, yMm, 45],
                      orientation: {
                        approach: "down",
                        jaw_yaw_degrees: jawYawDegrees,
                      },
                    },
                    max_joint_speed_degrees_per_second: 70,
                  },
                  {
                    goal: {
                      position_mm: [xMm, yMm, zMm],
                      orientation: {
                        approach: "down",
                        jaw_yaw_degrees: jawYawDegrees,
                      },
                    },
                    max_joint_speed_degrees_per_second: 50,
                  },
                ],
              },
            },
          ],
          beforeObs.revisions,
        );

        const afterObs = await robot.observeWhenReady({
          note: `block cal snap ${index + 1}`,
        });
        const armSnap = afterObs.data.arms.find((item) => item.arm === arm);
        const achievedPos = armSnap?.tool?.position;
        const actualXMm =
          achievedPos?.[0] !== undefined ? achievedPos[0] * 1000 : xMm;
        const actualYMm =
          achievedPos?.[1] !== undefined ? achievedPos[1] * 1000 : yMm;
        const actualZMm =
          achievedPos?.[2] !== undefined ? achievedPos[2] * 1000 : zMm;

        const jpeg = afterObs.cameras[options.overheadCamera];
        if (!jpeg) {
          log(
            `[calibrate-block ${index + 1}] failed to capture "${options.overheadCamera}", skipping`,
          );
          continue;
        }

        const seg = await options.samClient.segment({
          prompt: blockPrompt,
          jpeg,
          minConfidence: 0.3,
        });
        const best = seg.detections[0];
        if (!best) {
          log(
            `[calibrate-block ${index + 1}] SAM 3.1 found no "${blockPrompt}" (${seg.latencyMs}ms), skipping`,
          );
          continue;
        }

        const point: CalibrationPoint = {
          u: best.centroidNorm[0],
          v: best.centroidNorm[1],
          xMm: round1(actualXMm),
          yMm: round1(actualYMm),
          zMm: round1(actualZMm),
          source: "auto_calibrate",
          createdAt: Date.now(),
        };
        collectedPoints.push(point);
        options.db.addCalibrationPoint(rigFingerprint, point);
        log(
          `[calibrate-block ${index + 1}] matched pixel=(${point.u.toFixed(3)}, ${point.v.toFixed(3)}) <-> world=[${point.xMm}, ${point.yMm}]mm (conf=${best.confidence?.toFixed(2) ?? "?"}, ${seg.latencyMs}ms)`,
        );

        // Lift vertically at the same XY before moving horizontally to the next spot
        // (avoids dragging on the table or hitting joint-reversal waypoint errors).
        if (index < posesMm.length - 1) {
          const liftObs = await robot.observeWhenReady({
            note: `block cal lift ${index + 1}`,
          });
          await robot.execute(
            [
              {
                id: `cal_blk_lift_${index + 1}`,
                name: "action_sequence",
                arguments: {
                  steps: [
                    {
                      goal: {
                        position_mm: [xMm, yMm, 45],
                        orientation: {
                          approach: "down",
                          jaw_yaw_degrees: jawYawDegrees,
                        },
                      },
                      max_joint_speed_degrees_per_second: 65,
                    },
                  ],
                },
              },
            ],
            liftObs.revisions,
          );
        }
      }

      // Gently release the block at the last spot and return to default start pose [200, 0, 75]mm
      const obsRel = await robot.observeWhenReady({ note: "release" });
      const lastSpot = posesMm[posesMm.length - 1] ?? [200, 0, 4];
      await robot.execute(
        [
          {
            id: "cal_blk_release",
            name: "action_sequence",
            arguments: {
              steps: [
                {
                  gripper_opening: 0.9,
                  max_joint_speed_degrees_per_second: 70,
                },
                {
                  goal: {
                    position_mm: [lastSpot[0], lastSpot[1], 70],
                    orientation: {
                      approach: "down",
                      jaw_yaw_degrees: jawYawDegrees,
                    },
                  },
                  max_joint_speed_degrees_per_second: 75,
                },
                {
                  goal: {
                    position_mm: [200, 0, 75],
                    orientation: {
                      approach: "down",
                      jaw_yaw_degrees: jawYawDegrees,
                    },
                  },
                  gripper_opening: 0.8,
                  max_joint_speed_degrees_per_second: 80,
                },
              ],
            },
          },
        ],
        obsRel.revisions,
      );
    } finally {
      robot.close();
      await lease.return();
    }

    const allPoints = options.db.getCalibrationPoints(rigFingerprint);
    const transform = fitAffineTransform(allPoints, Date.now(), "tcp_grasp");
    if (transform) {
      options.db.saveCalibration(rigFingerprint, transform);
      log(
        `[calibrate-block] saved tabletop ${transform.homography ? "2D homography" : "affine"} transform (${transform.sampleCount} pts, RMSE=${transform.rmseMm} mm)`,
      );
    } else {
      log(
        `[calibrate-block] need at least 3 non-collinear points (got ${allPoints.length})`,
      );
    }

    return { rigFingerprint, collectedPoints, transform };
  } finally {
    connection.close();
  }
}
