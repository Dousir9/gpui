//! Rasterize each mesh into its own R8 mask before the window pass. The
//! regular depth buffer stays single-sampled and paint order stays unchanged.
mod layout;

use super::*;
use gpui::{Pixels, Point};
use layout::{Instance, Layout, Source};
use windows::Win32::Graphics::{
    Direct3D::D3D_PRIMITIVE_TOPOLOGY_TRIANGLELIST,
    Direct3D11::D3D11_FORMAT_SUPPORT_MULTISAMPLE_RESOLVE, Dxgi::Common::DXGI_FORMAT_R8_UNORM,
};

// Includes both the resolved and multisampled textures.
const MASK_BUDGET: u64 = 160 * 1024 * 1024;
const FORMAT: DXGI_FORMAT = DXGI_FORMAT_R8_UNORM;
const _: () = assert!(size_of::<Point<Pixels>>() == 8 && size_of::<Instance>() == 56);

struct Page {
    size: [u32; 2],
    samples: ID3D11Texture2D,
    target: Option<ID3D11RenderTargetView>,
    resolved: ID3D11Texture2D,
    view: Option<ID3D11ShaderResourceView>,
}

impl Page {
    fn new(device: &ID3D11Device, size: [u32; 2], count: u32) -> Result<Self> {
        let texture = |count, flags| -> Result<_> {
            let desc = D3D11_TEXTURE2D_DESC {
                Width: size[0],
                Height: size[1],
                MipLevels: 1,
                ArraySize: 1,
                Format: FORMAT,
                SampleDesc: DXGI_SAMPLE_DESC {
                    Count: count,
                    Quality: 0,
                },
                Usage: D3D11_USAGE_DEFAULT,
                BindFlags: flags,
                ..Default::default()
            };
            let mut output = None;
            // SAFETY: The device checks the requested size and sample count.
            unsafe { device.CreateTexture2D(&desc, None, Some(&mut output))? };
            output.context("creating triangle coverage texture")
        };
        let samples = texture(count, D3D11_BIND_RENDER_TARGET.0 as u32)?;
        let resolved = texture(1, D3D11_BIND_SHADER_RESOURCE.0 as u32)?;
        let (mut target, mut view) = (None, None);
        // SAFETY: The default views inherit the format of these typed textures.
        unsafe {
            device.CreateRenderTargetView(&samples, None, Some(&mut target))?;
            device.CreateShaderResourceView(&resolved, None, Some(&mut view))?;
        }
        anyhow::ensure!(
            target.is_some() && view.is_some(),
            "missing triangle coverage views"
        );
        Ok(Self {
            size,
            samples,
            target,
            resolved,
            view,
        })
    }
}

pub(super) struct Renderer {
    mask: PipelineState<Point<Pixels>>,
    fill: PipelineState<Instance>,
    samples: u32,
    pages: Vec<Page>,
    layout: Layout,
}

impl Renderer {
    fn samples(device: &ID3D11Device) -> Option<u32> {
        // SAFETY: These are capability queries on the current device.
        unsafe {
            let flags = device.CheckFormatSupport(FORMAT).ok()?;
            if flags & D3D11_FORMAT_SUPPORT_MULTISAMPLE_RESOLVE.0 as u32 == 0 {
                return None;
            }
            [4, 2]
                .into_iter()
                .find(|&n| device.CheckMultisampleQualityLevels(FORMAT, n).unwrap_or(0) > 0)
        }
    }

    fn new(device: &ID3D11Device) -> Result<Self> {
        let samples = Self::samples(device).context("R8 multisampling unavailable")?;
        Ok(Self {
            mask: PipelineState::new(
                device,
                "mesh_vertices",
                ShaderModule::MeshMask,
                256,
                create_opaque_blend_state(device)?,
            )?,
            fill: PipelineState::new(
                device,
                "mesh_placements",
                ShaderModule::MeshFill,
                64,
                create_blend_state(device)?,
            )?,
            samples,
            pages: Vec::new(),
            layout: Layout::default(),
        })
    }

    fn reserve_pages(&mut self, device: &ID3D11Device) {
        let mut budget = MASK_BUDGET / u64::from(self.samples + 1);
        let area = |[w, h]: [u32; 2]| u64::from(w) * u64::from(h);
        self.pages.truncate(self.layout.dimensions.len());
        for (i, &size) in self.layout.dimensions.iter().enumerate() {
            let size = size.map(|n| n.next_multiple_of(64));
            let reuse = self.pages.get(i).is_some_and(|p| {
                p.size[0] >= size[0]
                    && p.size[1] >= size[1]
                    && area(p.size) <= (2 * area(size)).min(budget)
            });
            if !reuse {
                if area(size) > budget {
                    self.pages.truncate(i);
                    break;
                }
                let Some(page) = Page::new(device, size, self.samples).log_err() else {
                    self.pages.truncate(i);
                    break;
                };
                if i < self.pages.len() {
                    self.pages[i] = page;
                } else {
                    self.pages.push(page);
                }
            }
            budget -= area(self.pages[i].size);
        }
    }

    fn prepare(
        &mut self,
        devices: &DirectXRendererDevices,
        batch: &ID3D11Buffer,
        paths: &[PaintedPath],
        width: u32,
        height: u32,
    ) -> Result<()> {
        let device = &devices.device;
        let context = &devices.device_context;
        self.layout.pack(paths, width, height);
        self.reserve_pages(device);
        let count = self
            .layout
            .assign(paths, |i| self.pages.get(i).map(|p| p.size));
        if count == 0 {
            return Ok(());
        }

        self.fill
            .update_buffer(device, context, &self.layout.instances)?;
        let vertices = &mut self.mask.instances;
        vertices.ensure_capacity(device, count)?;
        let uploads = self
            .layout
            .uploads
            .iter()
            .map(|&i| paths[i].mesh().expect("placed mesh").0.vertices());
        upload_slices(context, &vertices.buffer, count, uploads)?;

        set_pipeline_state(
            context,
            &[vertices.view.clone(), self.fill.instances.view.clone()],
            D3D_PRIMITIVE_TOPOLOGY_TRIANGLELIST,
            &self.mask.vertex,
            &self.mask.fragment,
            &self.mask.blend_state,
            &self.mask.depth_stencil_state,
        );
        let mut cursor = 0;
        // SAFETY: All views belong to this device. Pages are disjoint, the
        // matching resolve targets are single-sampled and unbound while written.
        // pre_draw restores the main target and viewport after this pass.
        unsafe {
            context.VSSetConstantBuffers(1, Some(&[Some(batch.clone())]));
            for (id, page) in self.pages.iter().enumerate() {
                context.ClearRenderTargetView(
                    page.target.as_ref().context("missing mesh target")?,
                    &[0.; 4],
                );
                context.OMSetRenderTargets(Some(slice::from_ref(&page.target)), None);
                set_viewport(context, page.size[0] as f32, page.size[1] as f32);
                while cursor < paths.len() {
                    if let Source::Page(index) = self.layout.sources[cursor] {
                        if index != id {
                            break;
                        }
                        update_batch_start(context, batch, cursor as u32)?;
                        let mesh = paths[cursor].mesh().expect("placed mesh").0;
                        context.Draw(mesh.vertices().len() as u32, 0);
                    }
                    cursor += 1;
                }
                context.OMSetRenderTargets(None, None);
                context.ResolveSubresource(&page.resolved, 0, &page.samples, 0, FORMAT);
            }
        }
        Ok(())
    }
}

impl D3D11Renderer {
    pub(super) fn prepare_meshes(&mut self, paths: &[PaintedPath]) -> Result<()> {
        let devices = self.devices.as_ref().context("devices missing")?;
        let meshes = &mut self.pipelines.meshes;
        if !paths.iter().any(|p| p.mesh().is_some()) {
            if let Some(Some(m)) = meshes.get_mut() {
                m.pages.clear();
                m.layout.sources.clear();
            }
            return Ok(());
        }
        meshes.get_or_init(|| Renderer::new(&devices.device).log_err());
        if let Some(Some(m)) = meshes.get_mut() {
            let batch = self
                .globals
                .batch_params_buffer
                .as_ref()
                .context("missing batch buffer")?;
            if let Err(e) = m.prepare(devices, batch, paths, self.width, self.height) {
                log::warn!("Falling back to tiled triangle paths: {e:#}");
                m.layout.sources.clear();
                m.pages.clear();
            }
        }
        Ok(())
    }

    pub(super) fn draw_path_batch(
        &self,
        paths: &[PaintedPath],
        range: Range<usize>,
        tile_cursor: &mut usize,
    ) -> Result<()> {
        let mut tiles = |r: Range<usize>| {
            let start = *tile_cursor;
            *tile_cursor += paths[r].iter().map(PaintedPath::tile_count).sum::<usize>();
            self.draw_paths(start..*tile_cursor)
        };
        let Some(meshes) = self.pipelines.active_meshes() else {
            return tiles(range);
        };
        let mut start = range.start;
        for group in meshes.layout.sources[range].chunk_by(|a, b| a == b) {
            let end = start + group.len();
            match group[0] {
                Source::Tiled => tiles(start..end)?,
                Source::Hidden => {}
                Source::Page(page) => {
                    meshes.fill.draw_range_with_texture(
                        &self
                            .devices
                            .as_ref()
                            .context("devices missing")?
                            .device_context,
                        slice::from_ref(&meshes.pages[page].view),
                        self.globals
                            .batch_params_buffer
                            .as_ref()
                            .context("missing batch buffer")?,
                        slice::from_ref(&self.globals.sampler),
                        start as u32,
                        group.len() as u32,
                    )?;
                }
            }
            start = end;
        }
        Ok(())
    }
}

impl DirectXRenderPipelines {
    fn active_meshes(&self) -> Option<&Renderer> {
        self.meshes
            .get()?
            .as_ref()
            .filter(|m| !m.layout.sources.is_empty())
    }

    pub(super) fn skip_tiling(&self, i: usize) -> bool {
        self.active_meshes()
            .is_some_and(|m| m.layout.sources[i] != Source::Tiled)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use gpui::{Bounds, ContentMask, TriangleMesh, point, px, rgba, size};

    #[test]
    fn clipped_mesh_union_and_tiled_paths_keep_scene_order() -> Result<()> {
        let p = |x, y| point(px(x), px(y));
        let (a, b, c) = (p(0., 0.), p(8., 0.), p(0., 8.));
        let mesh = TriangleMesh::new(vec![a, b, c, c, b, a]).unwrap();
        let path = |left, right, color| {
            let clip = ContentMask {
                bounds: Bounds::from_corners(p(left, 1.), p(right, 6.)),
            };
            PaintedPath::from_mesh(&mesh, 2., clip, rgba(color).into())
        };
        let mut scene = Scene::default();
        scene.insert_primitive(path(1.25, 6., 0xff000080));
        scene.insert_primitive(path(2.5, 5., 0x0000ffff).tiled());
        scene.insert_primitive(path(4., 5.5, 0x00ff00ff));
        scene.insert_primitive(path(5., 6., 0xffff00ff));
        scene.finish();

        let devices = DirectXDevices::new()?;
        let mut renderer = D3D11Renderer::new_offscreen(
            &devices,
            crate::headless::headless_font_rendering_params(),
        )?;
        renderer.try_resize(size(DevicePixels(16), DevicePixels(16)))?;
        let draw = |renderer: &mut D3D11Renderer| -> Result<image::RgbaImage> {
            renderer.render(&scene, [0., 0., 0., 1.])?;
            renderer.check_device()?;
            renderer.read_render_target()
        };
        let native = draw(&mut renderer)?;
        if Renderer::samples(&devices.device).is_some() {
            let meshes = renderer
                .pipelines
                .active_meshes()
                .context("expected native triangle coverage")?;
            assert_eq!(
                meshes.layout.sources,
                [
                    Source::Page(0),
                    Source::Tiled,
                    Source::Page(0),
                    Source::Page(0)
                ]
            );
            let target = meshes.pages[0].resolved.clone();
            // Half of the samples at x=2 lie left of the fractional clip.
            assert!((62..=66).contains(&native.get_pixel(2, 3).0[0]));
            assert_eq!(draw(&mut renderer)?, native);
            assert_eq!(
                renderer.pipelines.active_meshes().unwrap().pages[0].resolved,
                target
            );
        }
        // Simulate a device without multisampled R8 targets.
        *renderer.pipelines.meshes.get_mut().unwrap() = None;
        for image in [native, draw(&mut renderer)?] {
            let pixel = |x, y| image.get_pixel(x, y).0;
            assert_eq!(pixel(1, 3), [0, 0, 0, 255]);
            assert_eq!(pixel(3, 3), [128, 0, 0, 255]); // overlap only painted once
            assert_eq!(pixel(6, 3), [0, 0, 255, 255]);
            assert_eq!(pixel(8, 3), [0, 255, 0, 255]);
            assert_eq!(pixel(10, 3), [255, 255, 0, 255]);
            assert_eq!(pixel(10, 10), [0, 0, 0, 255]);
        }
        Ok(())
    }
}
