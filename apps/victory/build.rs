//! The executable's icon: the project logo (`docs/logo.png`) made into a
//! Windows icon group (16 to 256 px, PNG inside) in a compiled resource
//! file that the linker takes as it is (no resource compiler needed).

use std::path::{Path, PathBuf};

const SIZES: [u32; 7] = [16, 24, 32, 48, 64, 128, 256];

fn main() {
    let manifest =
        PathBuf::from(std::env::var_os("CARGO_MANIFEST_DIR").expect("CARGO_MANIFEST_DIR"));
    let logo = manifest.join("../../docs/logo.png");
    println!("cargo:rerun-if-changed={}", logo.display());
    println!("cargo:rerun-if-changed=build.rs");
    let windows = std::env::var("CARGO_CFG_TARGET_OS").is_ok_and(|os| os == "windows");
    let msvc = std::env::var("CARGO_CFG_TARGET_ENV").is_ok_and(|env| env == "msvc");
    if !windows || !msvc {
        return;
    }
    let out = PathBuf::from(std::env::var_os("OUT_DIR").expect("OUT_DIR"));
    let (w, h, rgba) = decode(&logo);
    let icons: Vec<Vec<u8>> = SIZES
        .iter()
        .map(|&s| encode(s, &square(&rgba, w, h, s)))
        .collect();
    let res = out.join("victory-icon.res");
    std::fs::write(&res, resource_file(&icons)).expect("write the icon resource");
    // link.exe reads a .res file given as an input like an object.
    println!("cargo:rustc-link-arg-bins={}", res.display());
}

/// The logo as straight RGBA, 8 bits a channel.
fn decode(path: &Path) -> (u32, u32, Vec<u8>) {
    let file = std::fs::File::open(path).expect("docs/logo.png");
    let mut decoder = png::Decoder::new(std::io::BufReader::new(file));
    decoder.set_transformations(png::Transformations::normalize_to_color8());
    let mut reader = decoder.read_info().expect("read the logo");
    let mut buf = vec![0; reader.output_buffer_size().expect("logo size")];
    let info = reader.next_frame(&mut buf).expect("decode the logo");
    buf.truncate(info.buffer_size());
    let rgba = match info.color_type {
        png::ColorType::Rgba => buf,
        png::ColorType::Rgb => buf
            .chunks(3)
            .flat_map(|p| [p[0], p[1], p[2], 255])
            .collect(),
        png::ColorType::GrayscaleAlpha => buf
            .chunks(2)
            .flat_map(|p| [p[0], p[0], p[0], p[1]])
            .collect(),
        png::ColorType::Grayscale => buf.iter().flat_map(|&g| [g, g, g, 255]).collect(),
        png::ColorType::Indexed => panic!("the logo's palette was not expanded"),
    };
    (info.width, info.height, rgba)
}

/// The picture fitted into a `size` square, centred, by area averaging with
/// premultiplied alpha (no dark fringes at the edges).
fn square(src: &[u8], w: u32, h: u32, size: u32) -> Vec<u8> {
    let scale = f64::from(size) / f64::from(w.max(h));
    let (dw, dh) = (f64::from(w) * scale, f64::from(h) * scale);
    let (ox, oy) = ((f64::from(size) - dw) / 2.0, (f64::from(size) - dh) / 2.0);
    let mut out = vec![0u8; (size * size * 4) as usize];
    for y in 0..size {
        for x in 0..size {
            // The destination pixel's footprint in source pixels.
            let sx0 = ((f64::from(x) - ox) / scale).max(0.0);
            let sx1 = ((f64::from(x + 1) - ox) / scale).min(f64::from(w));
            let sy0 = ((f64::from(y) - oy) / scale).max(0.0);
            let sy1 = ((f64::from(y + 1) - oy) / scale).min(f64::from(h));
            if sx1 <= sx0 || sy1 <= sy0 {
                continue;
            }
            let mut acc = [0f64; 4];
            let mut area = 0.0;
            let mut sy = sy0.floor();
            while sy < sy1 {
                let fy = (sy + 1.0).min(sy1) - sy.max(sy0);
                let mut sx = sx0.floor();
                while sx < sx1 {
                    let fx = (sx + 1.0).min(sx1) - sx.max(sx0);
                    let k = fx * fy;
                    let i = ((sy as u32 * w + sx as u32) * 4) as usize;
                    let a = f64::from(src[i + 3]) / 255.0;
                    for c in 0..3 {
                        acc[c] += f64::from(src[i + c]) * a * k;
                    }
                    acc[3] += a * k;
                    area += k;
                    sx += 1.0;
                }
                sy += 1.0;
            }
            // The part of the pixel outside the picture is transparent.
            let full = 1.0 / (scale * scale);
            let alpha = acc[3] / full.max(area);
            let o = ((y * size + x) * 4) as usize;
            if acc[3] > 0.0 {
                for c in 0..3 {
                    out[o + c] = (acc[c] / acc[3]).round().clamp(0.0, 255.0) as u8;
                }
            }
            out[o + 3] = (alpha * 255.0).round().clamp(0.0, 255.0) as u8;
        }
    }
    out
}

fn encode(size: u32, rgba: &[u8]) -> Vec<u8> {
    let mut bytes = Vec::new();
    let mut encoder = png::Encoder::new(&mut bytes, size, size);
    encoder.set_color(png::ColorType::Rgba);
    encoder.set_depth(png::BitDepth::Eight);
    let mut writer = encoder.write_header().expect("icon header");
    writer.write_image_data(rgba).expect("icon data");
    writer.finish().expect("icon end");
    bytes
}

const RT_ICON: u16 = 3;
const RT_GROUP_ICON: u16 = 14;
/// English (United States), as a resource compiler writes by default.
const LANGUAGE: u16 = 0x0409;

/// A 32-bit resource file: the empty first entry, one RT_ICON a size
/// (ids 1..), and the icon group (id 1) that names them.
fn resource_file(icons: &[Vec<u8>]) -> Vec<u8> {
    let mut res = Vec::new();
    entry(&mut res, 0, 0, 0, &[]);
    for (i, png) in icons.iter().enumerate() {
        entry(&mut res, RT_ICON, i as u16 + 1, 0x1010, png);
    }
    let mut group = Vec::new();
    group.extend_from_slice(&0u16.to_le_bytes()); // reserved
    group.extend_from_slice(&1u16.to_le_bytes()); // icons
    group.extend_from_slice(&(icons.len() as u16).to_le_bytes());
    for (i, (png, size)) in icons.iter().zip(SIZES).enumerate() {
        let side = if size >= 256 { 0 } else { size as u8 };
        group.extend_from_slice(&[side, side, 0, 0]);
        group.extend_from_slice(&1u16.to_le_bytes()); // planes
        group.extend_from_slice(&32u16.to_le_bytes()); // bits a pixel
        group.extend_from_slice(&(png.len() as u32).to_le_bytes());
        group.extend_from_slice(&(i as u16 + 1).to_le_bytes());
    }
    entry(&mut res, RT_GROUP_ICON, 1, 0x1030, &group);
    res
}

/// One resource: its header (type and name as ordinals) and its data, each
/// padded to four bytes.
fn entry(res: &mut Vec<u8>, kind: u16, name: u16, flags: u16, data: &[u8]) {
    let language = if kind == 0 { 0 } else { LANGUAGE };
    res.extend_from_slice(&(data.len() as u32).to_le_bytes());
    res.extend_from_slice(&32u32.to_le_bytes()); // header size
    res.extend_from_slice(&[0xFF, 0xFF]);
    res.extend_from_slice(&kind.to_le_bytes());
    res.extend_from_slice(&[0xFF, 0xFF]);
    res.extend_from_slice(&name.to_le_bytes());
    res.extend_from_slice(&0u32.to_le_bytes()); // data version
    res.extend_from_slice(&flags.to_le_bytes());
    res.extend_from_slice(&language.to_le_bytes());
    res.extend_from_slice(&0u32.to_le_bytes()); // version
    res.extend_from_slice(&0u32.to_le_bytes()); // characteristics
    res.extend_from_slice(data);
    while !res.len().is_multiple_of(4) {
        res.push(0);
    }
}
