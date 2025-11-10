use std::collections::HashMap;

use serde::Deserialize;
use sophus::autodiff::linalg::VecF64;
use sophus_lie::Isometry3F64;

pub type FrameId = i64;
pub type CamId = u64;

#[derive(Debug)]
pub struct CalibCorners {
    pub calib_corners: HashMap<FrameCamId, CalibCornerData>,
}

#[derive(Debug)]
pub struct CalibInitPoses {
    pub calib_init_poses: HashMap<FrameCamId, CalibInitPoseData>,
}

#[derive(Copy, Clone, Debug, Deserialize, Eq, Ord, PartialOrd, PartialEq, Hash)]
pub struct FrameCamId {
    #[serde(rename = "first")]
    pub frame_id: FrameId,
    #[serde(rename = "second")]
    pub cam_id: CamId,
}

#[derive(Debug)]
pub struct CalibCornerData {
    pub corners: Vec<VecF64<2>>,
    pub corner_ids: Vec<i32>,
}

#[derive(Debug)]
pub struct CalibInitPoseData {
    pub t_a_c: Isometry3F64,
    pub num_inliers: usize,
    pub reprojected_corners: Vec<VecF64<2>>,
}

#[derive(Debug)]
pub struct Calibration {
    pub t_i_c: Vec<Isometry3F64>,
    pub intrinsics: Vec<VecF64<6>>,
}
