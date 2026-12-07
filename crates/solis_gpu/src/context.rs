//! Adapter / device creation shared by the headless CLI and the viewer.

use anyhow::{anyhow, Context, Result};

pub struct GpuContext {
    pub instance: wgpu::Instance,
    pub adapter: wgpu::Adapter,
    pub device: wgpu::Device,
    pub queue: wgpu::Queue,
}

impl GpuContext {
    /// High-performance adapter without a surface.
    pub fn headless() -> Result<Self> {
        Self::with_instance(wgpu::Instance::default(), None)
    }

    pub fn with_instance(
        instance: wgpu::Instance,
        surface: Option<&wgpu::Surface<'_>>,
    ) -> Result<Self> {
        let adapter = pollster::block_on(instance.request_adapter(&wgpu::RequestAdapterOptions {
            power_preference: wgpu::PowerPreference::HighPerformance,
            force_fallback_adapter: false,
            compatible_surface: surface,
        }))
        .ok_or_else(|| anyhow!("no compatible GPU adapter found"))?;
        let timestamps = adapter.features() & wgpu::Features::TIMESTAMP_QUERY;
        let (device, queue) = pollster::block_on(adapter.request_device(
            &wgpu::DeviceDescriptor {
                label: Some("solis"),
                // Timestamps (when supported) time the fluid passes.
                required_features: timestamps,
                required_limits: adapter.limits(),
                memory_hints: wgpu::MemoryHints::Performance,
            },
            None,
        ))
        .context("request_device failed")?;
        // Default handler panics; validation errors are caught with error scopes instead.
        device.on_uncaptured_error(Box::new(|err| eprintln!("wgpu error: {err}")));
        Ok(Self {
            instance,
            adapter,
            device,
            queue,
        })
    }

    pub fn adapter_label(&self) -> String {
        let info = self.adapter.get_info();
        format!(
            "{} ({:?}, driver {})",
            info.name, info.backend, info.driver_info
        )
    }

    /// Runs `f` inside a validation error scope and turns errors into `Err`.
    pub fn validated<T>(&self, what: &str, f: impl FnOnce() -> T) -> Result<T> {
        self.device.push_error_scope(wgpu::ErrorFilter::Validation);
        let value = f();
        match pollster::block_on(self.device.pop_error_scope()) {
            Some(err) => Err(anyhow!("{what}: {err}")),
            None => Ok(value),
        }
    }
}
