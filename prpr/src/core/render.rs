use macroquad::{
    texture::{RenderTarget, Texture2D},
    window::get_internal_gl,
    miniquad::{RenderPass, Texture, TextureFormat, TextureParams},
};
use once_cell::sync::Lazy;
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::Mutex;

static C: AtomicU64 = AtomicU64::new(0);

/// Physical adapters seen by the renderer, rather than installed driver names.
#[derive(Clone, Debug, serde::Serialize, serde::Deserialize)]
pub struct RenderDevice {
    /// Position in `enumerate_physical_devices()`; used to make a child
    /// process open exactly this adapter via `MINIQUAD_VULKAN_DEVICE_INDEX`.
    pub index: usize,
    pub name: String,
    pub vendor_id: u32,
    pub device_id: u32,
    pub api_version: u32,
    pub integrated: bool,
    pub selected: bool,
    pub h264_encode: bool,
    pub hevc_encode: bool,
    pub av1_encode: bool,
}

/// Two adapters are only candidates for parallel rendering. The caller must
/// still create an encoder and validate real output on each selected device.
pub fn render_devices() -> Vec<RenderDevice> {
    let Some(context) = macroquad::window::miniquad_context().vulkan_context() else {
        return Vec::new();
    };
    unsafe {
        context.instance.enumerate_physical_devices().unwrap_or_default()
            .into_iter().enumerate().filter_map(|(index, device)| {
                let families = context.instance.get_physical_device_queue_family_properties(device);
                if !families.iter().any(|f| f.queue_flags.as_raw() & 1 != 0) {
                    return None;
                }
                let properties = context.instance.get_physical_device_properties(device);
                let extensions = context.instance.enumerate_device_extension_properties(device).ok()?;
                let has = |name: &[u8]| extensions.iter().any(|extension|
                    std::ffi::CStr::from_ptr(extension.extension_name.as_ptr()).to_bytes() == name);
                let video = has(b"VK_KHR_video_queue") && has(b"VK_KHR_video_encode_queue")
                    && families.iter().any(|f| f.queue_flags.as_raw() & 0x40 != 0);
                Some(RenderDevice {
                    index,
                    name: std::ffi::CStr::from_ptr(properties.device_name.as_ptr()).to_string_lossy().into_owned(),
                    vendor_id: properties.vendor_id, device_id: properties.device_id,
                    api_version: properties.api_version,
                    integrated: properties.device_type.as_raw() == 1,
                    selected: device == context.physical_device,
                    h264_encode: video && has(b"VK_KHR_video_encode_h264"),
                    hevc_encode: video && has(b"VK_KHR_video_encode_h265"),
                    av1_encode: video && has(b"VK_KHR_video_encode_av1"),
                })
            }).collect()
    }
}

pub fn begin_readback_cycle() {
    C.fetch_add(1, Ordering::Relaxed);
}

struct Rb {
    cache: Option<(u64, usize, Vec<f32>)>,
    target: Option<RenderTarget>,
    staging: Vec<u8>,
}

static RB: Lazy<Mutex<Rb>> = Lazy::new(|| Mutex::new(Rb { cache: None, target: None, staging: Vec::new() }));

pub struct MSRenderTarget {
    dim: (u32, u32),
    /// Multisampled pass resolving into `out[0]`; absent when the backend
    /// cannot multisample, in which case drawing goes to `out[0]` directly.
    inp: Option<RenderTarget>,
    out: [RenderTarget; 2],
}

fn new_rt(w: u32, h: u32) -> RenderTarget {
    let gl = unsafe { get_internal_gl() };
    let t = Texture::new_render_texture(
        gl.quad_context,
        TextureParams {
            width: w,
            height: h,
            format: TextureFormat::RGB8,
            ..Default::default()
        },
    );
    let p = RenderPass::new(gl.quad_context, t, None);
    RenderTarget { texture: Texture2D::from_miniquad_texture(t), render_pass: p }
}

impl MSRenderTarget {
    pub fn new(dim: (u32, u32), samples: u32) -> Self {
        let gl = unsafe { get_internal_gl() };
        let o0 = new_rt(dim.0, dim.1);
        let o1 = new_rt(dim.0, dim.1);

        let inp = if samples > 1 {
            let handle = o0.texture.raw_miniquad_texture_handle();
            let pass = RenderPass::new_multisampled(gl.quad_context, handle, samples);
            Some(RenderTarget { texture: o0.texture, render_pass: pass })
        } else {
            None
        };

        Self { dim, inp, out: [o0, o1] }
    }

    pub fn swap(&mut self) {
        self.out.swap(0, 1);
    }

    pub fn begin_frame(&mut self) {
        if let Some(input) = self.inp {
            if self.out[0].texture != input.texture {
                self.out.swap(0, 1);
            }
        }
    }

    pub fn input(&self) -> RenderTarget {
        self.inp.unwrap_or(self.out[0])
    }

    pub fn output(&self) -> RenderTarget {
        self.out[0]
    }

    pub fn old(&self) -> RenderTarget {
        self.out[1]
    }

    pub fn read_pixels_resized(&self, target_w: usize, target_h: usize) -> Vec<f32> {
        let cycle = C.load(Ordering::Relaxed);
        let len = target_w * target_h * 3;

        let mut st = RB.lock().unwrap_or_else(|p| p.into_inner());
        if let Some((cc, cl, d)) = st.cache.as_ref() {
            if *cc == cycle && *cl == len {
                return d.clone();
            }
        }
        let fresh = self.raw(&mut st, target_w, target_h);
        st.cache = Some((cycle, len, fresh.clone()));
        fresh
    }

    fn raw(&self, st: &mut Rb, tw: usize, th: usize) -> Vec<f32> {
        let gl = unsafe { get_internal_gl() };
        let rgba = tw * th * 4;

        let size_matches = st
            .target
            .as_ref()
            .map_or(false, |target| (target.texture.width(), target.texture.height()) == (tw as f32, th as f32));
        if !size_matches {
            if let Some(target) = st.target.take() {
                target.delete();
            }
            let texture = Texture::new_render_texture(
                gl.quad_context,
                TextureParams {
                    width: tw as u32,
                    height: th as u32,
                    format: TextureFormat::RGBA8,
                    ..Default::default()
                },
            );
            let render_pass = RenderPass::new(gl.quad_context, texture, None);
            st.target = Some(RenderTarget {
                texture: Texture2D::from_miniquad_texture(texture),
                render_pass,
            });
        }

        let target = st.target.as_ref().unwrap();
        gl.quad_context.copy_render_target(self.output().render_pass, target.render_pass);

        st.staging.clear();
        st.staging.resize(rgba, 0);
        target.texture.raw_miniquad_texture_handle().read_pixels(gl.quad_context, &mut st.staging);

        st.staging
            .chunks_exact(4)
            .flat_map(|pixel| [pixel[0] as f32 / 255.0, pixel[1] as f32 / 255.0, pixel[2] as f32 / 255.0])
            .collect()
    }
}

impl Drop for MSRenderTarget {
    fn drop(&mut self) {
        self.out[0].delete();
        self.out[1].delete();
    }
}
