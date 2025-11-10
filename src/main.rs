mod aptriltag;
pub mod common_types;
pub mod deserialize_util;
mod double_sphere;
mod double_sphere_reprojection;

use std::{fs, time::Instant};

use sophus_autodiff::{linalg::VecF64, params::HasParams};
use sophus_lie::{IsAffineGroup, Isometry3F64};
use sophus_opt::{
    nlls::{CostFn, CostTerms, LinearSolverType, OptParams, optimize_nlls},
    variables::{VarBuilder, VarFamily, VarKind},
};

use crate::{
    aptriltag::AprilGrid,
    common_types::{CalibCorners, CalibInitPoses, Calibration},
    double_sphere_reprojection::{
        DoubleSphereReprojectionCostTermLeft, DoubleSphereReprojectionCostTermRight,
    },
};

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let data = fs::read_to_string("data/euroc_calib/detected_corners.json")?;
    let calib_corners = serde_json::from_str::<CalibCorners>(&data)?.calib_corners;

    let data = fs::read_to_string("data/euroc_calib/init_poses.json")?;
    let calib_init_poses = serde_json::from_str::<CalibInitPoses>(&data)?.calib_init_poses;

    let data = fs::read_to_string("data/euroc_calib/calibration-double-sphere.json")?;
    let calib_cam = serde_json::from_str::<Calibration>(&data)?;

    let mut imu_to_world_poses = vec![Isometry3F64::default(); calib_corners.len() / 2];
    for (fcid, pose) in calib_init_poses {
        if fcid.cam_id == 0 {
            imu_to_world_poses[fcid.frame_id as usize] = pose.t_a_c;
        }
    }

    let aprilgrid = AprilGrid::new();

    const INTRINSICS: &str = "intrinsics";
    const IMU_TO_WORLD_POSES: &str = "imu_to_world_poses";
    const CAMERA_TO_IMU_POSES: &str = "camera_to_imu_poses";

    let var_pool = VarBuilder::new()
        .add_family(INTRINSICS, VarFamily::new(VarKind::Free, calib_cam.intrinsics))
        .add_family(IMU_TO_WORLD_POSES, VarFamily::new(VarKind::Free, imu_to_world_poses))
        .add_family(CAMERA_TO_IMU_POSES, VarFamily::new(VarKind::Free, vec![calib_cam.t_i_c[1]]))
        .build();

    let mut left_terms = Vec::new();
    let mut right_terms = Vec::new();

    for (&fcid, ccd) in calib_corners.iter() {
        for (&p_2d, &apriltag_id) in ccd.corners.iter().zip(ccd.corner_ids.iter()) {
            let p_3d = aprilgrid.aprilgrid_corner_pos_3d[apriltag_id as usize];
            if fcid.cam_id == 0 {
                left_terms.push(DoubleSphereReprojectionCostTermLeft::new(p_2d, p_3d, fcid));
            } else {
                right_terms.push(DoubleSphereReprojectionCostTermRight::new(p_2d, p_3d, fcid));
            }
        }
    }

    let right_cost_terms =
        CostTerms::new([INTRINSICS, IMU_TO_WORLD_POSES, CAMERA_TO_IMU_POSES], right_terms);
    let left_cost_terms = CostTerms::new([INTRINSICS, IMU_TO_WORLD_POSES], left_terms);

    let right_cost_fn = CostFn::new_boxed((), right_cost_terms);
    let left_cost_fn = CostFn::new_boxed((), left_cost_terms);

    let start = Instant::now();
    let solution = optimize_nlls(
        var_pool,
        vec![right_cost_fn, left_cost_fn],
        OptParams { num_iterations: 20, ..Default::default() },
    )
    .unwrap();
    println!("Solving took: {:?}\n", start.elapsed());

    let refined_variables = solution.variables;

    let intrinsics = refined_variables.get_members::<VecF64<6>>(INTRINSICS);
    println!("Intrinsics left: {:?}", intrinsics[0]);
    println!("Intrinsics right: {:?}\n", intrinsics[1]);

    let camera_to_imu_poses = refined_variables.get_members::<Isometry3F64>(CAMERA_TO_IMU_POSES);
    println!("camera to imu right rotation {}", camera_to_imu_poses[0].rotation());
    println!("camera to imu right translation {}", camera_to_imu_poses[0].translation());

    Ok(())
}
