use sophus_autodiff::linalg::VecF64;

const TAG_COLS: usize = 6; // number of apriltags horizontally
const TAG_ROWS: usize = 6; // number of apriltags vertically
const TAG_SIZE: f64 = 0.088; // size of apriltag, edge-to-edge (meters)
const TAG_SPACING: f64 = 0.3; // ratio of spacing between tags to tag size

pub struct AprilGrid {
    pub aprilgrid_corner_pos_3d: Vec<VecF64<3>>,
}

impl AprilGrid {
    pub fn new() -> Self {
        let x_corner_offsets = [0.0, TAG_SIZE, TAG_SIZE, 0.0];
        let y_corner_offsets = [0.0, 0.0, TAG_SIZE, TAG_SIZE];

        let mut aprilgrid_corner_pos_3d = vec![VecF64::<3>::zeros(); TAG_COLS * TAG_ROWS * 4];

        for y in 0..TAG_COLS {
            for x in 0..TAG_ROWS {
                let tag_id = TAG_ROWS * y + x;

                let x_offset = x as f64 * TAG_SIZE * (1.0 + TAG_SPACING);
                let y_offset = y as f64 * TAG_SIZE * (1.0 + TAG_SPACING);

                for i in 0..4 {
                    let corner_id = (tag_id << 2) + i;
                    let pos = &mut aprilgrid_corner_pos_3d[corner_id];
                    pos.x = x_offset + x_corner_offsets[i];
                    pos.y = y_offset + y_corner_offsets[i];
                }
            }
        }

        AprilGrid { aprilgrid_corner_pos_3d }
    }
}
