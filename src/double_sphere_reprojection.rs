use sophus::{autodiff::linalg::VecF64, prelude::*};
use sophus_autodiff::{
    dual::{DualScalar, DualVector},
    prelude::IsDualVector,
};
use sophus_lie::{Isometry3, Isometry3F64};
use sophus_opt::{
    nlls::{EvaluatedCostTerm, HasResidualFn, MakeEvaluatedCostTerm},
    robust_kernel,
    variables::VarKind,
};

use crate::{common_types::FrameCamId, double_sphere::ds_project};

#[derive(Clone, Debug)]
pub struct DoubleSphereReprojectionCostTermRight {
    p_2d: VecF64<2>,
    p_3d: VecF64<3>,
    idx_ref: [usize; 3],
}

impl DoubleSphereReprojectionCostTermRight {
    pub fn new(p_2d: VecF64<2>, p_3d: VecF64<3>, fcid: FrameCamId) -> Self {
        Self { p_2d, p_3d, idx_ref: [fcid.cam_id as usize, fcid.frame_id as usize, 0] }
    }

    pub fn residual<Scalar: IsSingleScalar<DM, DN>, const DM: usize, const DN: usize>(
        intrinsics: Scalar::Vector<6>,
        t_w_i: Isometry3<Scalar, 1, DM, DN>,
        t_i_c: Isometry3<Scalar, 1, DM, DN>,
        p_3d: Scalar::Vector<3>,
        p_2d: Scalar::Vector<2>,
    ) -> Scalar::Vector<2> {
        let p_3d_camera = t_i_c.inverse().transform(t_w_i.inverse().transform(p_3d));
        p_2d - ds_project::<Scalar, _, _>(intrinsics, p_3d_camera)
    }
}

impl HasResidualFn<18, 3, (), (VecF64<6>, Isometry3F64, Isometry3F64)>
    for DoubleSphereReprojectionCostTermRight
{
    fn idx_ref(&self) -> &[usize; 3] {
        &self.idx_ref
    }

    fn eval(
        &self,
        _global_constants: &(),
        idx: [usize; 3],
        (intrinsics, t_w_i, t_i_c): (VecF64<6>, Isometry3F64, Isometry3F64),
        var_kinds: [VarKind; 3],
        robust_kernel: Option<robust_kernel::RobustKernel>,
    ) -> EvaluatedCostTerm<18, 3> {
        // calculate residual
        let residual = Self::residual(intrinsics, t_w_i, t_i_c, self.p_3d, self.p_2d);

        // calculate jacobian wrt intrinsics
        let d0_res_fn = |x: DualVector<6, 6, 1>| {
            Self::residual::<DualScalar<6, 1>, _, _>(
                x,
                t_w_i.to_dual_c(),
                t_i_c.to_dual_c(),
                DualVector::from_real_vector(self.p_3d),
                DualVector::from_real_vector(self.p_2d),
            )
        };
        // calculate jacobian wrt camera poses
        let d1_res_fn = |x: DualVector<6, 6, 1>| -> DualVector<2, 6, 1> {
            Self::residual(
                DualVector::from_real_vector(intrinsics),
                Isometry3::exp(x) * t_w_i.to_dual_c(),
                t_i_c.to_dual_c(),
                DualVector::from_real_vector(self.p_3d),
                DualVector::from_real_vector(self.p_2d),
            )
        };
        // calculate jacobian wrt imu to camera transformation
        let d2_res_fn = |x: DualVector<6, 6, 1>| -> DualVector<2, 6, 1> {
            Self::residual(
                DualVector::from_real_vector(intrinsics),
                t_w_i.to_dual_c(),
                Isometry3::exp(x) * t_i_c.to_dual_c(),
                DualVector::from_real_vector(self.p_3d),
                DualVector::from_real_vector(self.p_2d),
            )
        };

        (
            || d0_res_fn(DualVector::var(*intrinsics.params())).jacobian(),
            || d1_res_fn(DualVector::var(VecF64::<6>::zeros())).jacobian(),
            || d2_res_fn(DualVector::var(VecF64::<6>::zeros())).jacobian(),
        )
            .make(idx, var_kinds, residual, robust_kernel, None)
    }
}

#[derive(Clone, Debug)]
pub struct DoubleSphereReprojectionCostTermLeft {
    p_2d: VecF64<2>,
    p_3d: VecF64<3>,
    idx_ref: [usize; 2],
}

impl DoubleSphereReprojectionCostTermLeft {
    pub fn new(p_2d: VecF64<2>, p_3d: VecF64<3>, fcid: FrameCamId) -> Self {
        Self { p_2d, p_3d, idx_ref: [fcid.cam_id as usize, fcid.frame_id as usize] }
    }

    pub fn residual<Scalar: IsSingleScalar<DM, DN>, const DM: usize, const DN: usize>(
        intrinsics: Scalar::Vector<6>,
        t_w_i: Isometry3<Scalar, 1, DM, DN>,
        p_3d: Scalar::Vector<3>,
        p_2d: Scalar::Vector<2>,
    ) -> Scalar::Vector<2> {
        let p_3d_camera = t_w_i.inverse().transform(p_3d);
        p_2d - ds_project::<Scalar, _, _>(intrinsics, p_3d_camera)
    }
}

impl HasResidualFn<12, 2, (), (VecF64<6>, Isometry3F64)> for DoubleSphereReprojectionCostTermLeft {
    fn idx_ref(&self) -> &[usize; 2] {
        &self.idx_ref
    }

    fn eval(
        &self,
        _global_constants: &(),
        idx: [usize; 2],
        (intrinsics, t_w_i): (VecF64<6>, Isometry3F64),
        var_kinds: [VarKind; 2],
        robust_kernel: Option<robust_kernel::RobustKernel>,
    ) -> EvaluatedCostTerm<12, 2> {
        // calculate residual
        let residual = Self::residual(intrinsics, t_w_i, self.p_3d, self.p_2d);

        // calculate jacobian wrt intrinsics
        let d0_res_fn = |x: DualVector<6, 6, 1>| {
            Self::residual::<DualScalar<6, 1>, _, _>(
                x,
                t_w_i.to_dual_c(),
                DualVector::from_real_vector(self.p_3d),
                DualVector::from_real_vector(self.p_2d),
            )
        };
        // calculate jacobian wrt camera poses
        let d1_res_fn = |x: DualVector<6, 6, 1>| -> DualVector<2, 6, 1> {
            Self::residual(
                DualVector::from_real_vector(intrinsics),
                Isometry3::exp(x) * t_w_i.to_dual_c(),
                DualVector::from_real_vector(self.p_3d),
                DualVector::from_real_vector(self.p_2d),
            )
        };

        (
            || d0_res_fn(DualVector::var(*intrinsics.params())).jacobian(),
            || d1_res_fn(DualVector::var(VecF64::<6>::zeros())).jacobian(),
        )
            .make(idx, var_kinds, residual, robust_kernel, None)
    }
}
