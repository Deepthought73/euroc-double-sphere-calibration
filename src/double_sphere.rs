use sophus_autodiff::prelude::*;

pub fn ds_project<Scalar: IsSingleScalar<DM, DN>, const DM: usize, const DN: usize>(
    intrinsics: Scalar::Vector<6>,
    p_3d: Scalar::Vector<3>,
) -> Scalar::Vector<2> {
    let fx = intrinsics.elem(0);
    let fy = intrinsics.elem(1);
    let cx = intrinsics.elem(2);
    let cy = intrinsics.elem(3);
    let xi = intrinsics.elem(4);
    let alpha = intrinsics.elem(5);

    let x = p_3d.elem(0);
    let y = p_3d.elem(1);
    let z = p_3d.elem(2);

    let r2 = x * x + y * y;
    let d1 = (r2 + z * z).sqrt();
    let d2 = (r2 + (xi * d1 + z) * (xi * d1 + z)).sqrt();

    let norm = alpha * d2 + (Scalar::from_f64(1.) - alpha) * (xi * d1 + z);
    let mx = x / norm;
    let my = y / norm;

    Scalar::Vector::<2>::from_array([fx * mx + cx, fy * my + cy])
}

/*
#[derive(Debug, Clone, Copy)]
pub struct DoubleSphereDistortionImpl<
    S: IsScalar<BATCH, DM, DN>,
    const BATCH: usize,
    const DM: usize,
    const DN: usize,
> {
    phantom: PhantomData<S>,
}

impl<S: IsScalar<BATCH, DM, DN>, const BATCH: usize, const DM: usize, const DN: usize>
    IsParamsImpl<S, 6, BATCH, DM, DN> for DoubleSphereDistortionImpl<S, BATCH, DM, DN>
{
    fn are_params_valid(_params: S::Vector<6>) -> S::Mask {
        S::Mask::all_true()
    }

    fn params_examples() -> Vec<S::Vector<6>> {
        vec![S::Vector::<6>::from_f64_array([
            1.0, 1.0, 0.0, 0.0, 0.0, 0.0,
        ])]
    }

    fn invalid_params_examples() -> Vec<S::Vector<6>> {
        vec![
            S::Vector::<6>::from_f64_array([0.0, 1.0, 0.0, 0.0, 0.0, 0.0]),
            S::Vector::<6>::from_f64_array([1.0, 0.0, 0.0, 0.0, 0.0, 0.0]),
        ]
    }
}

impl<S: IsScalar<BATCH, DM, DN>, const BATCH: usize, const DM: usize, const DN: usize>
    IsCameraDistortionImpl<S, 2, 6, BATCH, DM, DN>
    for DoubleSphereDistortionImpl<S, BATCH, DM, DN>
{
    fn identity_params() -> S::Vector<6> {
        let mut params = S::Vector::<6>::zeros();
        params.elem_mut(0) = <S>::ones();
        params.elem_mut(1) = <S>::ones();
        params
    }

    fn distort<PA, PO>(params: PA, proj_point_in_camera_z1_plane: PO) -> S::Vector<2>
    where
        PA: Borrow<S::Vector<6>>,
        PO: Borrow<S::Vector<2>>,
    {
        let params = params.borrow();
        let proj_point_in_camera_z1_plane = proj_point_in_camera_z1_plane.borrow();

        let fx = params.elem(0);
        let fy = params.elem(1);
        let cx = params.elem(2);
        let cy = params.elem(3);
        let xi = params.elem(4);
        let alpha = params.elem(5);

        let x = proj_point_in_camera_z1_plane.elem(0);
        let y = proj_point_in_camera_z1_plane.elem(1);
        let z = S::from_f64(1.);

        let r2 = x * x + y * y;
        let d1 = (r2 + z * z).sqrt();
        let d2 = (r2 + (xi * d1 + z) * (xi * d1 + z)).sqrt();

        let norm = alpha * d2 + (S::from_f64(1.) - alpha) * (xi * d1 + z);
        let mx = x / norm;
        let my = y / norm;

        S::Vector::<2>::from_array([fx * mx + cx, fy * my + cy])
    }

    fn undistort<PA, PO>(params: PA, distorted_point: PO) -> S::Vector<2>
    where
        PA: Borrow<S::Vector<6>>,
        PO: Borrow<S::Vector<2>>,
    {
        let params = params.borrow();
        let distorted_point = distorted_point.borrow();
        let fx = params.elem(0);
        let fy = params.elem(1);
        let cx = params.elem(2);
        let cy = params.elem(3);
        let xi = params.elem(4);
        let alpha = params.elem(5);

        let mx = (distorted_point.elem(0) - cx) / fx;
        let my = (distorted_point.elem(1) - cy) / fy;

        let r2 = mx * mx + my * my;
        let mz = (S::from_f64(1.) - alpha * alpha * r2)
            / (alpha * (S::from_f64(1.) - (S::from_f64(2.) * alpha - S::from_f64(1.)) * r2).sqrt()
                + S::from_f64(1.)
                - alpha);

        let tmp = (mz * xi + (mz * mz + (S::from_f64(1.) - xi * xi) * r2).sqrt()) / (mz * mz + r2);

        let x = mx * tmp;
        let y = my * tmp;
        let z = mz * tmp - xi;

        S::Vector::<2>::from_array([x / z, y / z])
    }

    fn dx_distort_x<PA, PO>(params: PA, proj_point_in_camera_z1_plane: PO) -> S::Matrix<2, 2>
    where
        PA: Borrow<S::Vector<6>>,
        PO: Borrow<S::Vector<2>>,
    {
        let params = params.borrow();
        let proj_point_in_camera_z1_plane = proj_point_in_camera_z1_plane.borrow();

        let d0_res_fn =
            |x: DualVector<2, 2, 1>| Self::distort(&S::DualVector::from_f64_array(params), &x);

        todo!()
    }

    fn dx_distort_params<PA, PO>(params: PA, proj_point_in_camera_z1_plane: PO) -> S::Matrix<2, 6>
    where
        PA: Borrow<S::Vector<6>>,
        PO: Borrow<S::Vector<2>>,
    {
        let params = params.borrow();
        let proj_point_in_camera_z1_plane = proj_point_in_camera_z1_plane.borrow();

        let fx = params.elem(0);
        let fy = params.elem(1);
        let alpha = params.elem(4);
        let beta = params.elem(5);

        let x = proj_point_in_camera_z1_plane.elem(0);
        let y = proj_point_in_camera_z1_plane.elem(1);

        let r2 = x * x + y * y;
        let rho2 = beta * r2 + S::from_f64(1.0);
        let rho = rho2.sqrt();

        let norm = alpha * rho + (S::from_f64(1.0) - alpha);

        // Compute partial derivatives
        let drho2_dbeta = r2;
        let drho_dbeta = drho2_dbeta / (S::from_f64(2.0) * rho);

        let dnorm_dalpha = rho - S::from_f64(1.0);
        let dnorm_dbeta = alpha * drho_dbeta;

        let mx = x / norm;
        let my = y / norm;

        let dmx_dalpha = -x * dnorm_dalpha / (norm * norm);
        let dmy_dalpha = -y * dnorm_dalpha / (norm * norm);

        let dmx_dbeta = -x * dnorm_dbeta / (norm * norm);
        let dmy_dbeta = -y * dnorm_dbeta / (norm * norm);

        S::Matrix::<2, 6>::from_array2([
            [
                mx,
                S::zero(),
                S::ones(),
                S::zero(),
                fx * dmx_dalpha,
                fx * dmx_dbeta,
            ],
            [
                S::zero(),
                my,
                S::zero(),
                S::ones(),
                fy * dmy_dalpha,
                fy * dmy_dbeta,
            ],
        ])
    }
}
*/
