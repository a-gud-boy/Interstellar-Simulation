pub const STAR_CATALOG_BIN: &[u8] =
    include_bytes!("../../../sims/starflight/assets/star_catalog.bin");

pub fn parse_star_catalog() -> (u32, &'static [u8]) {
    assert!(
        STAR_CATALOG_BIN.len() >= 16,
        "Embedded star_catalog.bin truncated header"
    );
    let magic = u32::from_le_bytes(STAR_CATALOG_BIN[0..4].try_into().unwrap());
    let version = u32::from_le_bytes(STAR_CATALOG_BIN[4..8].try_into().unwrap());
    let count = u32::from_le_bytes(STAR_CATALOG_BIN[8..12].try_into().unwrap());
    assert_eq!(magic, 0x5241_5453, "Invalid star_catalog.bin magic header");
    assert_eq!(version, 1, "Unsupported star_catalog.bin version");
    let expected_len = 16 + (count as usize) * 16;
    assert_eq!(
        STAR_CATALOG_BIN.len(),
        expected_len,
        "star_catalog.bin payload size mismatch"
    );
    (count, &STAR_CATALOG_BIN[16..])
}
