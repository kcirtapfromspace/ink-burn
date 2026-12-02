//! The float32 matrix product (`burn_kernels::product`) as this program uses it: its test
//! hook, and the list of the model's own products for the `products` command.
pub use burn_kernels::product::*;

/// The environment variable of the test hook: `tuned` hands this port's float32 products
/// back to Burn's autotuner (the port as it was before the fault was found), any other
/// value names the cubek kernel to use. For tests of the self-check only; a record made
/// with it says so.
pub const TEST_HOOK: &str = "INK_BURN_TEST_PRODUCT";

/// The float32 products of the model at full size for `batch` windows, as (name, rows M,
/// depth K, columns N): the pieces of each 3x3x3 convolution as the `matmul` convolution
/// cuts them (`conv::Gathers`), then the nine 1x1x1 convolutions as the float32 pass meets
/// them, then the four of the decoder on the small tensor, where the half pass's `up-first`
/// puts them.
pub fn model_products(batch: usize) -> Vec<(String, [usize; 3])> {
    use crate::conv::IM2COL_LIMIT;
    use crate::layers::LAYERS;
    let mut all = Vec::new();
    for layer in LAYERS {
        let [od, oh, ow] = layer.output();
        let depth = 27 * layer.channels;
        let per_plane = oh * ow * depth * batch;
        let planes = (IM2COL_LIMIT / per_plane).clamp(1, od);
        let mut sizes = vec![planes];
        if od % planes != 0 {
            sizes.push(od % planes);
        }
        for size in sizes {
            let name = if size == planes {
                layer.name.to_string()
            } else {
                format!("{}.last-piece", layer.name)
            };
            all.push((name, [batch * size * oh * ow, depth, layer.out]));
        }
    }
    // Level i has 48, 96, 192, 384, 640 channels on 16x128x128, 16x64x64, 8x32x32, 4x16x16,
    // 2x8x8 positions.
    let widths = [48usize, 96, 192, 384, 640];
    let positions = [
        16 * 128 * 128usize,
        16 * 64 * 64,
        8 * 32 * 32,
        4 * 16 * 16,
        128,
    ];
    for (j, i) in (0..4).rev().enumerate() {
        all.push((
            format!("up.{j}"),
            [batch * positions[i], widths[i + 1], widths[i]],
        ));
        all.push((
            format!("up.{j}.up-first"),
            [batch * positions[i + 1], widths[i + 1], widths[i]],
        ));
        all.push((
            format!("fuse.{j}"),
            [batch * positions[i], 2 * widths[i], widths[i]],
        ));
    }
    all.push(("head".to_string(), [batch * positions[0], widths[0], 1]));
    all
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_model_has_these_products() {
        let all = model_products(1);
        let find = |name: &str| all.iter().find(|(n, _)| n == name).map(|(_, s)| *s);
        // The stem's matrix is whole: 16 x 128 x 128 positions of 27 values.
        assert_eq!(find("stem"), Some([262_144, 27, 48]));
        // Level 0: 2^26 / (128 * 128 * 1296) = 3 planes a piece, and one plane left.
        assert_eq!(find("level0"), Some([49_152, 1296, 48]));
        assert_eq!(find("level0.last-piece"), Some([16_384, 1296, 48]));
        assert_eq!(find("level4"), Some([128, 17_280, 640]));
        assert_eq!(find("level4.last-piece"), None);
        assert_eq!(find("up.0"), Some([1024, 640, 384]));
        assert_eq!(find("up.0.up-first"), Some([128, 640, 384]));
        assert_eq!(find("fuse.3"), Some([262_144, 96, 48]));
        assert_eq!(find("head"), Some([262_144, 48, 1]));
        // Two windows a batch: twice the rows where a piece still fits.
        let two = model_products(2);
        assert!(
            two.iter()
                .any(|(n, s)| n == "head" && *s == [524_288, 48, 1])
        );
    }
}
