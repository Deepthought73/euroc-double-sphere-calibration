use std::collections::HashMap;

use serde::{Deserialize, Deserializer};
use sophus::{
    autodiff::linalg::VecF64,
    nalgebra::{Quaternion, UnitQuaternion},
};
use sophus_lie::{Isometry3F64, Rotation3F64};

use crate::common_types::{
    CalibCornerData, CalibCorners, CalibInitPoseData, CalibInitPoses, Calibration, FrameCamId,
};

#[derive(Deserialize)]
struct RawPoint2 {
    value0: f64,
    value1: f64,
}

impl From<RawPoint2> for VecF64<2> {
    fn from(value: RawPoint2) -> Self {
        Self::new(value.value0, value.value1)
    }
}

#[derive(Deserialize)]
struct RawCalibCornerData {
    value0: Vec<RawPoint2>,
    value1: Vec<i32>,
}

#[derive(Deserialize)]
struct RawCalibCornerEntry {
    key: FrameCamId,
    value: RawCalibCornerData,
}

#[derive(Deserialize)]
struct RawDetectedCorners {
    value0: Vec<RawCalibCornerEntry>,
}

impl<'de> Deserialize<'de> for CalibCorners {
    fn deserialize<D>(deserializer: D) -> Result<Self, D::Error>
    where
        D: Deserializer<'de>,
    {
        let raw = RawDetectedCorners::deserialize(deserializer)?;
        let mut calib_corners = HashMap::new();
        for entry in raw.value0 {
            calib_corners.insert(
                entry.key,
                CalibCornerData {
                    corners: entry.value.value0.into_iter().map(From::from).collect(),
                    corner_ids: entry.value.value1,
                },
            );
        }
        Ok(Self { calib_corners })
    }
}

#[derive(Deserialize)]
struct RawPose {
    px: f64,
    py: f64,
    pz: f64,
    qx: f64,
    qy: f64,
    qz: f64,
    qw: f64,
}

impl RawPose {
    fn to_sophus(&self) -> Isometry3F64 {
        let quat =
            UnitQuaternion::from_quaternion(Quaternion::new(self.qw, self.qx, self.qy, self.qz));
        let rotation = Rotation3F64::from(quat);
        let translation = VecF64::<3>::new(self.px, self.py, self.pz);
        Isometry3F64::from_rotation_and_translation(rotation, translation)
    }
}

#[derive(Deserialize)]
struct RawCalibInitPoseData {
    value0: RawPose,
    value1: usize,
    value2: Vec<RawPoint2>,
}

#[derive(Deserialize)]
struct RawCalibInitPoseEntry {
    key: FrameCamId,
    value: RawCalibInitPoseData,
}

#[derive(Deserialize)]
struct RawCalibInitPoses {
    value0: Vec<RawCalibInitPoseEntry>,
}

impl<'de> Deserialize<'de> for CalibInitPoses {
    fn deserialize<D>(deserializer: D) -> Result<Self, D::Error>
    where
        D: Deserializer<'de>,
    {
        let raw = RawCalibInitPoses::deserialize(deserializer)?;
        let mut calib_init_poses = HashMap::new();
        for entry in raw.value0 {
            calib_init_poses.insert(
                entry.key,
                CalibInitPoseData {
                    t_a_c: entry.value.value0.to_sophus(),
                    num_inliers: entry.value.value1,
                    reprojected_corners: entry.value.value2.into_iter().map(From::from).collect(),
                },
            );
        }
        Ok(Self { calib_init_poses })
    }
}

#[derive(Deserialize)]
struct RawIntrinsics {
    fx: f64,
    fy: f64,
    cx: f64,
    cy: f64,
    xi: f64,
    alpha: f64,
}

impl RawIntrinsics {
    fn to_sophus(&self) -> VecF64<6> {
        VecF64::<6>::new(self.fx, self.fy, self.cx, self.cy, self.xi, self.alpha)
    }
}

#[derive(Deserialize)]
struct RawCalibration {
    #[serde(rename = "cam.T_i_c")]
    t_i_c: Vec<RawPose>,
    #[serde(rename = "cam.intrinsics")]
    intrinsics: Vec<RawIntrinsics>,
}

#[derive(Deserialize)]
struct RawCalibrationRoot {
    value0: RawCalibration,
}

impl<'de> Deserialize<'de> for Calibration {
    fn deserialize<D>(deserializer: D) -> Result<Self, D::Error>
    where
        D: Deserializer<'de>,
    {
        let raw = RawCalibrationRoot::deserialize(deserializer)?;
        Ok(Self {
            t_i_c: raw.value0.t_i_c.iter().map(RawPose::to_sophus).collect(),
            intrinsics: raw.value0.intrinsics.iter().map(RawIntrinsics::to_sophus).collect(),
        })
    }
}
