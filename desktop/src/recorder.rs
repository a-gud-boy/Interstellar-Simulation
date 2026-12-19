use std::fs;
use std::io::BufWriter;
use std::path::{Path, PathBuf};
use std::sync::mpsc::{self, SyncSender};
use std::sync::{Arc, Mutex};
use std::thread::JoinHandle;
use std::time::{SystemTime, UNIX_EPOCH};

use image::ImageEncoder;
use image::codecs::png::{CompressionType, FilterType, PngEncoder};

#[derive(Copy, Clone, Debug, Eq, PartialEq)]
pub enum RecorderMode {
    Live,
    Turntable,
    Evolution,
}

impl RecorderMode {
    pub fn as_i32(self) -> i32 {
        match self {
            RecorderMode::Live => 0,
            RecorderMode::Turntable => 1,
            RecorderMode::Evolution => 2,
        }
    }

    pub fn from_i32(v: i32) -> Self {
        match v {
            0 => RecorderMode::Live,
            2 => RecorderMode::Evolution,
            _ => RecorderMode::Turntable,
        }
    }

    pub fn slug(self) -> &'static str {
        match self {
            RecorderMode::Live => "live",
            RecorderMode::Turntable => "turntable",
            RecorderMode::Evolution => "evolution",
        }
    }
}

struct FrameJob {
    path: PathBuf,
    width: u32,
    height: u32,
    rgba: Vec<u8>,
}

fn write_fast_png(path: &Path, width: u32, height: u32, rgba: &[u8]) -> Result<(), String> {
    let file = fs::File::create(path).map_err(|e| e.to_string())?;
    let writer = BufWriter::with_capacity(64 * 1024, file);
    let encoder = PngEncoder::new_with_quality(writer, CompressionType::Fast, FilterType::Sub);
    encoder
        .write_image(rgba, width, height, image::ExtendedColorType::Rgba8)
        .map_err(|e| e.to_string())
}

pub struct CinemaRecorder {
    pub mode: RecorderMode,
    pub fps: u32,
    pub duration_sec: u32,
    pub frame_index: u32,
    pub total_frames: u32,
    pub output_dir: PathBuf,
    tx: Option<SyncSender<FrameJob>>,
    workers: Vec<JoinHandle<()>>,
    buffer_pool: Arc<Mutex<Vec<Vec<u8>>>>,
}

impl CinemaRecorder {
    pub fn start(
        base_dir: &Path,
        sim_slug: &str,
        mode: RecorderMode,
        fps: u32,
        duration_sec: u32,
    ) -> std::io::Result<Self> {
        let safe_fps = fps.clamp(15, 60);
        let safe_dur = duration_sec.clamp(2, 30);
        let total_frames = (safe_fps * safe_dur).clamp(2, 600);
        let ts = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .map(|d| d.as_secs())
            .unwrap_or(0);
        let output_dir = base_dir.join(format!("{}_{}_{}", sim_slug, mode.slug(), ts));
        fs::create_dir_all(&output_dir)?;

        let manifest = format!(
            "sim={sim_slug}\n\
             mode={}\n\
             fps={safe_fps}\n\
             duration_sec={safe_dur}\n\
             planned_frames={total_frames}\n\
             ffmpeg=ffmpeg -framerate {safe_fps} -i frame_%04d.png -c:v libx264 -crf 16 -pix_fmt yuv420p {sim_slug}-{}.mp4\n",
            mode.slug(),
            mode.slug()
        );
        fs::write(output_dir.join("manifest.txt"), manifest)?;

        let num_workers = std::thread::available_parallelism()
            .map(|n| n.get())
            .unwrap_or(2)
            .clamp(1, 4);
        let max_pooled_buffers = num_workers + 4;
        let (tx, rx) = mpsc::sync_channel::<FrameJob>((num_workers * 2).max(4));
        let shared_rx = Arc::new(Mutex::new(rx));
        let buffer_pool: Arc<Mutex<Vec<Vec<u8>>>> =
            Arc::new(Mutex::new(Vec::with_capacity(max_pooled_buffers)));

        let mut workers = Vec::with_capacity(num_workers);
        for worker_idx in 0..num_workers {
            let rx_clone = Arc::clone(&shared_rx);
            let pool_clone = Arc::clone(&buffer_pool);
            let handle = std::thread::Builder::new()
                .name(format!("cinema-png-{worker_idx}"))
                .spawn(move || {
                    loop {
                        let job = {
                            let guard = match rx_clone.lock() {
                                Ok(g) => g,
                                Err(_) => break,
                            };
                            match guard.recv() {
                                Ok(job) => job,
                                Err(_) => break,
                            }
                        };
                        if let Err(err) =
                            write_fast_png(&job.path, job.width, job.height, &job.rgba)
                        {
                            eprintln!(
                                "[interstellar-desktop] Failed writing {}: {err}",
                                job.path.display()
                            );
                        }
                        if let Ok(mut pool) = pool_clone.lock()
                            && pool.len() < max_pooled_buffers
                        {
                            pool.push(job.rgba);
                        }
                    }
                })
                .expect("Failed to spawn cinema recorder PNG worker thread");
            workers.push(handle);
        }

        Ok(Self {
            mode,
            fps: safe_fps,
            duration_sec: safe_dur,
            frame_index: 0,
            total_frames,
            output_dir,
            tx: Some(tx),
            workers,
            buffer_pool,
        })
    }

    pub fn fixed_dt(&self) -> f32 {
        1.0 / self.fps.max(1) as f32
    }

    pub fn progress_u(&self) -> f32 {
        if self.total_frames <= 1 {
            return 1.0;
        }
        (self.frame_index as f32 / (self.total_frames - 1) as f32).clamp(0.0, 1.0)
    }

    pub fn turntable_drag_delta(&self, viewport_w: f32, viewport_h: f32) -> f32 {
        let min_dim = viewport_w.min(viewport_h).max(320.0);
        (std::f32::consts::TAU / 3.0) * min_dim / self.total_frames.max(1) as f32
    }

    /// Borrows a reusable RGBA frame buffer from the worker pool (or allocates on first use).
    pub fn take_buffer(&self, byte_len: usize) -> Vec<u8> {
        if let Ok(mut pool) = self.buffer_pool.lock()
            && let Some(mut buf) = pool.pop()
        {
            buf.resize(byte_len, 0);
            return buf;
        }
        vec![0u8; byte_len]
    }

    /// Reserves the next 1-based frame index for an asynchronous GPU readback capture.
    /// Returns `(frame_number, reached_total_frames)`.
    pub fn next_capture_slot(&mut self) -> (u32, bool) {
        self.frame_index += 1;
        (self.frame_index, self.frame_index >= self.total_frames)
    }

    /// Enqueues a completed readback buffer for parallel fast PNG encoding at `frame_{:04}.png`.
    pub fn push_numbered_frame(
        &self,
        frame_number: u32,
        width: u32,
        height: u32,
        rgba: Vec<u8>,
    ) {
        let path = self
            .output_dir
            .join(format!("frame_{:04}.png", frame_number));
        if let Some(tx) = &self.tx {
            let _ = tx.send(FrameJob {
                path,
                width,
                height,
                rgba,
            });
        }
    }

    pub fn push_frame(&mut self, width: u32, height: u32, rgba: Vec<u8>) -> bool {
        let (frame_number, done) = self.next_capture_slot();
        self.push_numbered_frame(frame_number, width, height, rgba);
        done
    }

    pub fn finish(mut self) -> (PathBuf, u32) {
        self.tx.take();
        for handle in self.workers.drain(..) {
            let _ = handle.join();
        }
        (self.output_dir.clone(), self.frame_index)
    }
}

impl Drop for CinemaRecorder {
    fn drop(&mut self) {
        self.tx.take();
        for handle in self.workers.drain(..) {
            let _ = handle.join();
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn recorder_turntable_delta_sums_to_full_orbit() {
        let mut rec = CinemaRecorder {
            mode: RecorderMode::Turntable,
            fps: 30,
            duration_sec: 4,
            frame_index: 0,
            total_frames: 120,
            output_dir: PathBuf::from("."),
            tx: None,
            workers: Vec::new(),
            buffer_pool: Arc::new(Mutex::new(Vec::new())),
        };
        let dx = rec.turntable_drag_delta(1280.0, 720.0);
        let scale = 1.0 / 720.0;
        let total_az = dx * scale * 3.0 * rec.total_frames as f32;
        assert!((total_az - std::f32::consts::TAU).abs() < 1e-3);
        assert!((rec.fixed_dt() - 1.0 / 30.0).abs() < 1e-5);
        assert!(!rec.push_frame(2, 2, vec![0; 16]));
        assert_eq!(rec.frame_index, 1);
    }

    #[test]
    fn recorder_parallel_fast_png_writes_exact_rgba_and_reuses_buffers() {
        let tmp_base = std::env::temp_dir().join(format!(
            "interstellar_rec_test_{}",
            std::process::id()
        ));
        let _ = fs::remove_dir_all(&tmp_base);
        let mut rec =
            CinemaRecorder::start(&tmp_base, "testsim", RecorderMode::Live, 15, 2).unwrap();
        let pixels = vec![12u8, 34, 56, 255, 200, 150, 100, 255, 0, 0, 0, 255, 255, 255, 255, 255];
        for _ in 0..4 {
            let mut buf = rec.take_buffer(pixels.len());
            buf.copy_from_slice(&pixels);
            let (idx, _) = rec.next_capture_slot();
            rec.push_numbered_frame(idx, 2, 2, buf);
        }
        let (out_dir, count) = rec.finish();
        assert_eq!(count, 4);
        for idx in 1..=4 {
            let decoded = image::open(out_dir.join(format!("frame_{idx:04}.png")))
                .unwrap()
                .to_rgba8();
            assert_eq!(decoded.dimensions(), (2, 2));
            assert_eq!(decoded.into_raw(), pixels);
        }
        let _ = fs::remove_dir_all(&tmp_base);
    }
}
