/*
 * This Source Code Form is subject to the terms of the Mozilla Public
 * License, v. 2.0. If a copy of the MPL was not distributed with this
 * file, You can obtain one at https://mozilla.org/MPL/2.0/.
 */

//! GPU content gate (opt-in prototype): falsify client-claimed damage by
//! comparing the composited output against the previous frame entirely in
//! VRAM.
//!
//! Damage on the Wayland path is client metadata (`wl_surface.damage`), not
//! evidence of change: an always-rendering client (an immediate-mode GUI
//! re-presenting identical pixels every vsync) keeps the zero-copy encoder
//! producing a full-rate stream of a still image. The CPU/readback paths
//! hash pixels and are immune; the zero-copy path never sees pixels — and
//! this gate keeps it that way. The comparison is a fragment pass over the
//! claimed-damage bounding box (`texelFetch` both frames, `discard` when
//! equal) counted by an `ANY_SAMPLES_PASSED` occlusion query, so only the
//! query's boolean ever crosses to the CPU.
//!
//! The previous frame does not otherwise exist anywhere (the offscreen
//! buffer is re-rendered in place with age-1 partial damage), so the gate
//! maintains its own copy: a frame-sized texture refreshed GPU-to-GPU via
//! `CopyTexSubImage2D` only when a comparison finds a real change. The
//! invariant is that `prev` always matches the frame the encoder last saw
//! (equal frames leave it untouched *because* they are equal), so a
//! suppressed frame can never desynchronize the viewer.
//!
//! Opt-in via `PIXELFLUX_GPU_CONTENT_GATE=1|true` (prototype; a real
//! upstreaming would put this on CaptureSettings). Requires an OpenGL ES 3
//! context for occlusion queries + `texelFetch`. Every unexpected condition
//! fails OPEN — the frame is reported as changed — so the gate can only
//! ever suppress provably identical frames, never lose a real one.

use smithay::backend::allocator::dmabuf::Dmabuf;
use smithay::backend::renderer::gles::{ffi, GlesRenderer};
use smithay::backend::renderer::ImportDma;
use smithay::utils::{Physical, Rectangle};

const VERT_SRC: &[u8] = b"#version 300 es
void main() {
    // Fullscreen triangle from gl_VertexID; no VBO/attributes needed.
    vec2 p = vec2(float((gl_VertexID & 1) << 2) - 1.0,
                  float((gl_VertexID & 2) << 1) - 1.0);
    gl_Position = vec4(p, 0.0, 1.0);
}\0";

const FRAG_SRC: &[u8] = b"#version 300 es
precision highp float;
uniform highp sampler2D u_curr;
uniform highp sampler2D u_prev;
out vec4 frag;
void main() {
    ivec2 px = ivec2(gl_FragCoord.xy);
    // texelFetch: integer addressing, no filtering: exact 8-bit compare.
    if (texelFetch(u_curr, px, 0) == texelFetch(u_prev, px, 0)) {
        discard;
    }
    frag = vec4(1.0);
}\0";

/// GL object handles plus the dimensions they were allocated for.
struct GlObjects {
    program: ffi::types::GLuint,
    u_curr: ffi::types::GLint,
    u_prev: ffi::types::GLint,
    prev_tex: ffi::types::GLuint,
    /// R8 renderbuffer: the compare pass needs a framebuffer for fragment
    /// coverage, but writes nothing (discard + query); R8 keeps it cheap.
    rbo: ffi::types::GLuint,
    draw_fbo: ffi::types::GLuint,
    /// Read framebuffer the current frame's texture is attached to, source
    /// of the `CopyTexSubImage2D` refresh of `prev_tex`.
    read_fbo: ffi::types::GLuint,
    query: ffi::types::GLuint,
    width: i32,
    height: i32,
}

pub struct GpuContentGate {
    enabled: bool,
    /// None = not probed yet; Some(false) = probed and unusable (stays off).
    supported: Option<bool>,
    gl: Option<GlObjects>,
    /// prev_tex holds the last frame the encoder saw. False until the first
    /// full-frame seed copy (and again after resize/reconfigure).
    prev_valid: bool,
    pub compared: u64,
    pub suppressed: u64,
}

impl GpuContentGate {
    pub fn from_env() -> Self {
        let enabled = std::env::var("PIXELFLUX_GPU_CONTENT_GATE")
            .map(|v| v == "1" || v.eq_ignore_ascii_case("true"))
            .unwrap_or(false);
        if enabled {
            println!("[Wayland] GPU content gate enabled (PIXELFLUX_GPU_CONTENT_GATE).");
        }
        GpuContentGate {
            enabled,
            supported: None,
            gl: None,
            prev_valid: false,
            compared: 0,
            suppressed: 0,
        }
    }

    pub fn is_enabled(&self) -> bool {
        self.enabled && self.supported != Some(false)
    }

    /// The offscreen buffer was replaced or resized: the prev copy no longer
    /// corresponds to anything. Objects are re-created lazily at the new size.
    pub fn invalidate(&mut self) {
        self.prev_valid = false;
    }

    /// True iff the composited frame in `buffer` provably equals the previous
    /// frame within the claimed-damage region. Any error, the first frame
    /// after (re)start/resize, and unsupported contexts return false.
    ///
    /// `damage` may be empty even though the caller saw damage (a latched
    /// flag from a tick whose rects were discarded while the delivery slot
    /// was full) — that compares, and on change refreshes, the full frame.
    pub fn frame_unchanged(
        &mut self,
        renderer: &mut GlesRenderer,
        buffer: &Dmabuf,
        width: i32,
        height: i32,
        damage: &[Rectangle<i32, Physical>],
    ) -> bool {
        if !self.is_enabled() || width <= 0 || height <= 0 {
            return false;
        }

        // Cached inside smithay (existing_dmabuf_texture), so per-tick import
        // of the long-lived offscreen buffer is a lookup, not an EGL import.
        let curr = match renderer.import_dmabuf(buffer, None) {
            Ok(t) => t,
            Err(e) => {
                eprintln!("[Wayland] content gate: dmabuf import failed ({e:?}); disabling.");
                self.supported = Some(false);
                return false;
            }
        };
        let curr_id = curr.tex_id();

        // Compare region: union bbox of the claimed rects (clamped), or the
        // full frame when the rects were lost to the latch. Outside claimed
        // damage the buffer was not re-rendered this tick, so it still equals
        // the previous frame by the damage tracker's own contract.
        let (bx, by, bw, bh) = if damage.is_empty() {
            (0, 0, width, height)
        } else {
            let mut x0 = i32::MAX;
            let mut y0 = i32::MAX;
            let mut x1 = i32::MIN;
            let mut y1 = i32::MIN;
            for r in damage {
                x0 = x0.min(r.loc.x);
                y0 = y0.min(r.loc.y);
                x1 = x1.max(r.loc.x + r.size.w);
                y1 = y1.max(r.loc.y + r.size.h);
            }
            let x0 = x0.clamp(0, width);
            let y0 = y0.clamp(0, height);
            let x1 = x1.clamp(0, width);
            let y1 = y1.clamp(0, height);
            if x1 <= x0 || y1 <= y0 {
                return false;
            }
            (x0, y0, x1 - x0, y1 - y0)
        };

        let result = renderer.with_context(|gl| unsafe {
            self.run_gl(gl, curr_id, width, height, (bx, by, bw, bh))
        });
        match result {
            Ok(unchanged) => unchanged,
            Err(e) => {
                eprintln!("[Wayland] content gate: GL context error ({e:?}); disabling.");
                self.supported = Some(false);
                false
            }
        }
    }

    /// The GL half. Runs with the renderer's context current, on the same
    /// thread and command queue the compositor rendered on, so the compare
    /// is ordered after the render without extra sync; reading the query
    /// result is the (single, intentional) point that waits for the GPU.
    unsafe fn run_gl(
        &mut self,
        gl: &ffi::Gles2,
        curr_id: ffi::types::GLuint,
        width: i32,
        height: i32,
        bbox: (i32, i32, i32, i32),
    ) -> bool {
        let (bx, by, bw, bh) = bbox;
        if self.supported.is_none() {
            self.supported = Some(Self::probe(gl));
            if self.supported == Some(false) {
                eprintln!(
                    "[Wayland] content gate: OpenGL ES 3 occlusion queries unavailable; disabling."
                );
            }
        }
        if self.supported != Some(true) {
            return false;
        }

        // (Re)create objects on first use and on resize.
        let recreate = match self.gl {
            Some(ref o) => o.width != width || o.height != height,
            None => true,
        };
        if recreate {
            if let Some(o) = self.gl.take() {
                Self::destroy(gl, o);
            }
            self.prev_valid = false;
            self.gl = Self::create(gl, width, height);
            if self.gl.is_none() {
                self.supported = Some(false);
                return false;
            }
        }
        let o = self.gl.as_ref().unwrap();

        // Attach the current frame to the read FBO: source for both the
        // seed/refresh copies; completeness doubles as an import sanity check.
        gl.BindFramebuffer(ffi::READ_FRAMEBUFFER, o.read_fbo);
        gl.FramebufferTexture2D(
            ffi::READ_FRAMEBUFFER,
            ffi::COLOR_ATTACHMENT0,
            ffi::TEXTURE_2D,
            curr_id,
            0,
        );
        if gl.CheckFramebufferStatus(ffi::READ_FRAMEBUFFER) != ffi::FRAMEBUFFER_COMPLETE {
            gl.BindFramebuffer(ffi::FRAMEBUFFER, 0);
            eprintln!("[Wayland] content gate: current-frame FBO incomplete; disabling.");
            self.supported = Some(false);
            return false;
        }

        if !self.prev_valid {
            // Seed: prev := whole current frame; report "changed" (unknown).
            gl.BindTexture(ffi::TEXTURE_2D, o.prev_tex);
            gl.CopyTexSubImage2D(ffi::TEXTURE_2D, 0, 0, 0, 0, 0, width, height);
            gl.BindTexture(ffi::TEXTURE_2D, 0);
            gl.BindFramebuffer(ffi::FRAMEBUFFER, 0);
            self.prev_valid = true;
            return false;
        }

        // Compare pass over the damage bbox. No color/depth writes: fragments
        // discard when equal, and the occlusion query counts survivors.
        let mut saved_viewport: [ffi::types::GLint; 4] = [0; 4];
        gl.GetIntegerv(ffi::VIEWPORT, saved_viewport.as_mut_ptr());

        gl.BindFramebuffer(ffi::DRAW_FRAMEBUFFER, o.draw_fbo);
        gl.Viewport(0, 0, width, height);
        gl.Disable(ffi::BLEND);
        gl.Disable(ffi::DEPTH_TEST);
        gl.Disable(ffi::STENCIL_TEST);
        gl.Enable(ffi::SCISSOR_TEST);
        gl.Scissor(bx, by, bw, bh);
        gl.ColorMask(ffi::FALSE, ffi::FALSE, ffi::FALSE, ffi::FALSE);

        gl.UseProgram(o.program);
        gl.ActiveTexture(ffi::TEXTURE0);
        gl.BindTexture(ffi::TEXTURE_2D, curr_id);
        gl.Uniform1i(o.u_curr, 0);
        gl.ActiveTexture(ffi::TEXTURE1);
        gl.BindTexture(ffi::TEXTURE_2D, o.prev_tex);
        gl.Uniform1i(o.u_prev, 1);

        gl.BeginQuery(ffi::ANY_SAMPLES_PASSED, o.query);
        gl.DrawArrays(ffi::TRIANGLES, 0, 3);
        gl.EndQuery(ffi::ANY_SAMPLES_PASSED);

        let mut any_diff: ffi::types::GLuint = 0;
        gl.GetQueryObjectuiv(o.query, ffi::QUERY_RESULT, &mut any_diff);

        // Restore what the compositor's next pass expects.
        gl.ColorMask(ffi::TRUE, ffi::TRUE, ffi::TRUE, ffi::TRUE);
        gl.Disable(ffi::SCISSOR_TEST);
        gl.UseProgram(0);
        gl.BindTexture(ffi::TEXTURE_2D, 0);
        gl.ActiveTexture(ffi::TEXTURE0);
        gl.BindTexture(ffi::TEXTURE_2D, 0);
        gl.Viewport(
            saved_viewport[0],
            saved_viewport[1],
            saved_viewport[2],
            saved_viewport[3],
        );

        self.compared += 1;
        let unchanged = any_diff == 0;
        if unchanged {
            // prev already equals curr inside the bbox (that is what we just
            // proved) and outside it by the damage contract: no copy needed.
            self.suppressed += 1;
        } else {
            // Refresh prev inside the bbox so it tracks what the encoder is
            // about to see. Outside the bbox curr == prev already.
            gl.BindTexture(ffi::TEXTURE_2D, o.prev_tex);
            gl.CopyTexSubImage2D(ffi::TEXTURE_2D, 0, bx, by, bx, by, bw, bh);
            gl.BindTexture(ffi::TEXTURE_2D, 0);
        }
        gl.BindFramebuffer(ffi::FRAMEBUFFER, 0);

        if gl.GetError() != ffi::NO_ERROR {
            eprintln!("[Wayland] content gate: GL error during compare; disabling.");
            self.supported = Some(false);
            return false;
        }
        unchanged
    }

    /// ES3 entry points present? (The bindings are GLES 3.2 loaded lazily —
    /// on a 2.0-only context the query/texelFetch machinery is absent.)
    unsafe fn probe(gl: &ffi::Gles2) -> bool {
        gl.GenQueries.is_loaded()
            && gl.BeginQuery.is_loaded()
            && gl.EndQuery.is_loaded()
            && gl.GetQueryObjectuiv.is_loaded()
            && gl.CopyTexSubImage2D.is_loaded()
    }

    unsafe fn compile(gl: &ffi::Gles2, kind: ffi::types::GLenum, src: &[u8]) -> Option<ffi::types::GLuint> {
        let shader = gl.CreateShader(kind);
        let ptr = src.as_ptr() as *const ffi::types::GLchar;
        gl.ShaderSource(shader, 1, &ptr, std::ptr::null());
        gl.CompileShader(shader);
        let mut ok: ffi::types::GLint = 0;
        gl.GetShaderiv(shader, ffi::COMPILE_STATUS, &mut ok);
        if ok == 0 {
            let mut log = [0u8; 512];
            let mut len: ffi::types::GLsizei = 0;
            gl.GetShaderInfoLog(shader, 512, &mut len, log.as_mut_ptr() as *mut _);
            eprintln!(
                "[Wayland] content gate: shader compile failed: {}",
                String::from_utf8_lossy(&log[..len.max(0) as usize])
            );
            gl.DeleteShader(shader);
            return None;
        }
        Some(shader)
    }

    unsafe fn create(gl: &ffi::Gles2, width: i32, height: i32) -> Option<GlObjects> {
        let vs = Self::compile(gl, ffi::VERTEX_SHADER, VERT_SRC)?;
        let fs = match Self::compile(gl, ffi::FRAGMENT_SHADER, FRAG_SRC) {
            Some(fs) => fs,
            None => {
                gl.DeleteShader(vs);
                return None;
            }
        };
        let program = gl.CreateProgram();
        gl.AttachShader(program, vs);
        gl.AttachShader(program, fs);
        gl.LinkProgram(program);
        gl.DeleteShader(vs);
        gl.DeleteShader(fs);
        let mut ok: ffi::types::GLint = 0;
        gl.GetProgramiv(program, ffi::LINK_STATUS, &mut ok);
        if ok == 0 {
            eprintln!("[Wayland] content gate: program link failed.");
            gl.DeleteProgram(program);
            return None;
        }
        let u_curr = gl.GetUniformLocation(program, c"u_curr".as_ptr() as *const _);
        let u_prev = gl.GetUniformLocation(program, c"u_prev".as_ptr() as *const _);

        let mut prev_tex: ffi::types::GLuint = 0;
        gl.GenTextures(1, &mut prev_tex);
        gl.BindTexture(ffi::TEXTURE_2D, prev_tex);
        gl.TexImage2D(
            ffi::TEXTURE_2D,
            0,
            ffi::RGBA8 as ffi::types::GLint,
            width,
            height,
            0,
            ffi::RGBA,
            ffi::UNSIGNED_BYTE,
            std::ptr::null(),
        );
        gl.TexParameteri(ffi::TEXTURE_2D, ffi::TEXTURE_MIN_FILTER, ffi::NEAREST as _);
        gl.TexParameteri(ffi::TEXTURE_2D, ffi::TEXTURE_MAG_FILTER, ffi::NEAREST as _);
        gl.BindTexture(ffi::TEXTURE_2D, 0);

        let mut rbo: ffi::types::GLuint = 0;
        gl.GenRenderbuffers(1, &mut rbo);
        gl.BindRenderbuffer(ffi::RENDERBUFFER, rbo);
        gl.RenderbufferStorage(ffi::RENDERBUFFER, ffi::R8, width, height);
        gl.BindRenderbuffer(ffi::RENDERBUFFER, 0);

        let mut draw_fbo: ffi::types::GLuint = 0;
        gl.GenFramebuffers(1, &mut draw_fbo);
        gl.BindFramebuffer(ffi::FRAMEBUFFER, draw_fbo);
        gl.FramebufferRenderbuffer(
            ffi::FRAMEBUFFER,
            ffi::COLOR_ATTACHMENT0,
            ffi::RENDERBUFFER,
            rbo,
        );
        let complete = gl.CheckFramebufferStatus(ffi::FRAMEBUFFER) == ffi::FRAMEBUFFER_COMPLETE;
        gl.BindFramebuffer(ffi::FRAMEBUFFER, 0);

        let mut read_fbo: ffi::types::GLuint = 0;
        gl.GenFramebuffers(1, &mut read_fbo);

        let mut query: ffi::types::GLuint = 0;
        gl.GenQueries(1, &mut query);

        let objects = GlObjects {
            program,
            u_curr,
            u_prev,
            prev_tex,
            rbo,
            draw_fbo,
            read_fbo,
            query,
            width,
            height,
        };
        if !complete || gl.GetError() != ffi::NO_ERROR {
            eprintln!("[Wayland] content gate: FBO/object setup failed.");
            Self::destroy(gl, objects);
            return None;
        }
        Some(objects)
    }

    unsafe fn destroy(gl: &ffi::Gles2, o: GlObjects) {
        gl.DeleteQueries(1, &o.query);
        gl.DeleteFramebuffers(1, &o.draw_fbo);
        gl.DeleteFramebuffers(1, &o.read_fbo);
        gl.DeleteRenderbuffers(1, &o.rbo);
        gl.DeleteTextures(1, &o.prev_tex);
        gl.DeleteProgram(o.program);
    }
}
