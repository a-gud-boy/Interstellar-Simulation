pub const MILKYWAY_4K_JPEG: &[u8] = include_bytes!("../../../shared/assets/milkyway_4k.jpg");

#[derive(Clone)]
pub struct RgbaImageData {
    pub width: u32,
    pub height: u32,
    pub pixels: Vec<u8>,
}

pub fn decode_real_milkyway_4k() -> RgbaImageData {
    let img = image::load_from_memory_with_format(MILKYWAY_4K_JPEG, image::ImageFormat::Jpeg)
        .expect("Embedded milkyway_4k.jpg must decode")
        .to_rgba8();
    let (width, height) = img.dimensions();
    RgbaImageData {
        width,
        height,
        pixels: img.into_raw(),
    }
}
