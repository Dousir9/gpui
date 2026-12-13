//! Native triangle coverage for Apple's Metal backend.
//! Keep the regular GPUI color/depth pass single-sampled. Build one R8 mask
//! per mesh in a paged atlas before that pass, then composite in scene order.
use super::*;
use objc2_metal::{MTLScissorRect, MTLTextureType};

type Texture = Retained<ProtocolObject<dyn MTLTexture>>;
type Pipeline = Retained<ProtocolObject<dyn MTLRenderPipelineState>>;
const PAGE_SIDE: usize = 4096;
const MAX_TEXELS: usize = 64 * 1024 * 1024;

#[derive(Clone, Copy)]
struct Placement {
    page: usize,
    rect: MTLScissorRect,
    screen: [f32; 4],
    clip: [f32; 4],
}

struct Page {
    resolved: Texture,
    samples: Option<Texture>,
}

impl Page {
    fn new(
        device: &ProtocolObject<dyn MTLDevice>,
        width: usize,
        height: usize,
        sample_count: usize,
        memoryless: bool,
    ) -> Result<Self> {
        let d = MTLTextureDescriptor::new();
        // SAFETY: Both dimensions are nonzero, bounded by the layout and
        // checked by Metal when allocating the texture.
        unsafe {
            d.setWidth(width);
            d.setHeight(height);
        }
        d.setPixelFormat(MTLPixelFormat::R8Unorm);
        d.setStorageMode(MTLStorageMode::Private);
        d.setUsage(MTLTextureUsage::RenderTarget | MTLTextureUsage::ShaderRead);
        let resolved = device
            .newTextureWithDescriptor(&d)
            .context("allocating resolved triangle mask")?;
        let samples = if sample_count > 1 {
            d.setTextureType(MTLTextureType::Type2DMultisample);
            // SAFETY: new() only selects a sample count supported by this device.
            unsafe {
                d.setSampleCount(sample_count);
            }
            d.setUsage(MTLTextureUsage::RenderTarget);
            if memoryless {
                d.setStorageMode(MTLStorageMode::Memoryless);
            }
            Some(
                device
                    .newTextureWithDescriptor(&d)
                    .context("allocating MSAA triangle mask")?,
            )
        } else {
            None
        };
        Ok(Self { resolved, samples })
    }

    fn begin(
        &self,
        command: &ProtocolObject<dyn MTLCommandBuffer>,
    ) -> Result<Retained<ProtocolObject<dyn MTLRenderCommandEncoder>>> {
        let pass = MTLRenderPassDescriptor::new();
        // SAFETY: slot zero is a valid color attachment.
        let color = unsafe { pass.colorAttachments().objectAtIndexedSubscript(0) };
        color.setLoadAction(MTLLoadAction::Clear);
        color.setClearColor(MTLClearColor {
            red: 0.,
            green: 0.,
            blue: 0.,
            alpha: 0.,
        });
        if let Some(msaa) = &self.samples {
            color.setTexture(Some(msaa));
            color.setResolveTexture(Some(&self.resolved));
            color.setStoreAction(MTLStoreAction::MultisampleResolve);
        } else {
            color.setTexture(Some(&self.resolved));
            color.setStoreAction(MTLStoreAction::Store);
        }
        command
            .renderCommandEncoderWithDescriptor(&pass)
            .context("encoding triangle masks")
    }
}

pub(super) struct MeshRenderer {
    mask: Pipeline,
    fill: Pipeline,
    samples: usize,
    memoryless: bool,
    pages: Vec<Page>,
    placements: Vec<Option<Placement>>,
}

impl MeshRenderer {
    pub(super) fn new(
        device: &ProtocolObject<dyn MTLDevice>,
        library: &ProtocolObject<dyn MTLLibrary>,
        memoryless: bool,
    ) -> Result<Self> {
        let samples = if device.supportsTextureSampleCount(4) {
            4
        } else if device.supportsTextureSampleCount(2) {
            2
        } else {
            1
        };
        let d = MTLRenderPipelineDescriptor::new();
        let vertex = library
            .newFunctionWithName(&NSString::from_str("mesh_mask_vertex"))
            .context("locating mesh vertex shader")?;
        let fragment = library
            .newFunctionWithName(&NSString::from_str("mesh_mask_fragment"))
            .context("locating mesh fragment shader")?;
        d.setVertexFunction(Some(&vertex));
        d.setFragmentFunction(Some(&fragment));
        d.setRasterSampleCount(samples);
        // SAFETY: slot zero is a valid color attachment. Blending stays off
        // so self-intersections of one translucent line do not darken.
        let color = unsafe { d.colorAttachments().objectAtIndexedSubscript(0) };
        color.setPixelFormat(MTLPixelFormat::R8Unorm);
        let mask = device
            .newRenderPipelineStateWithDescriptor_error(&d)
            .context("compiling mesh mask pipeline")?;
        let fill = build_pipeline_state(
            device,
            library,
            "mesh paint",
            "mesh_fill_vertex",
            "mesh_fill_fragment",
            MTLPixelFormat::BGRA8Unorm,
            true,
        )?;
        Ok(Self {
            mask,
            fill,
            samples,
            memoryless,
            pages: Vec::new(),
            placements: Vec::new(),
        })
    }

    pub(super) fn layout(
        &mut self,
        device: &ProtocolObject<dyn MTLDevice>,
        paths: &[PaintedPath],
        viewport: Size<DevicePixels>,
    ) {
        self.placements.clear();
        if !paths.iter().any(|p| p.mesh().is_some()) {
            self.pages.clear();
            return;
        }
        let vw = viewport.width.0 as usize;
        let vh = viewport.height.0 as usize;
        let mut dimensions = Vec::<(usize, usize)>::new();
        let (mut x, mut y, mut row) = (0usize, 0usize, 0usize);
        let (mut page_width, mut page_height) = (PAGE_SIDE, PAGE_SIDE);
        self.placements.resize(paths.len(), None);
        for (i, path) in paths.iter().enumerate() {
            let Some((_, _, paint)) = path.mesh() else {
                continue;
            };
            let c = paint.content_mask.bounds;
            let b = paint.bounds;
            let clip = [
                c.origin.x.0.max(0.),
                c.origin.y.0.max(0.),
                c.right().0.min(vw as f32),
                c.bottom().0.min(vh as f32),
            ];
            let left = b.origin.x.0.max(clip[0]);
            let top = b.origin.y.0.max(clip[1]);
            let right = b.right().0.min(clip[2]);
            let bottom = b.bottom().0.min(clip[3]);
            if !(right > left && bottom > top) {
                continue;
            }
            let screen = [left.floor(), top.floor(), right.ceil(), bottom.ceil()];
            let width = (screen[2] - screen[0]) as usize;
            let height = (screen[3] - screen[1]) as usize;
            if x + width > page_width {
                x = 0;
                y += row;
                row = 0;
            }
            if dimensions.is_empty() || width > page_width || y + height > page_height {
                page_width = PAGE_SIDE.max(width);
                page_height = PAGE_SIDE.max(height);
                dimensions.push((0, 0));
                (x, y, row) = (0, 0, 0);
            }
            let page = dimensions.len() - 1;
            let rect = MTLScissorRect {
                x,
                y,
                width,
                height,
            };
            self.placements[i] = Some(Placement {
                page,
                rect,
                clip,
                screen,
            });
            x += width;
            row = row.max(height);
            dimensions[page].0 = dimensions[page].0.max(x);
            dimensions[page].1 = dimensions[page].1.max(y + row);
        }
        self.pages.truncate(dimensions.len());
        let mut texels = 0usize;
        for (index, (width, height)) in dimensions.into_iter().enumerate() {
            let w = width.next_multiple_of(64).min(width.max(PAGE_SIDE));
            let h = height.next_multiple_of(64).min(height.max(PAGE_SIDE));
            if w * h > MAX_TEXELS - texels {
                self.pages.truncate(index);
                break;
            }
            let reuse = self.pages.get(index).filter(|page| {
                let t = &page.resolved;
                let area = t.width() * t.height();
                t.width() >= w
                    && t.height() >= h
                    && area <= 2 * w * h
                    && area <= MAX_TEXELS - texels
            });
            texels += reuse.map_or(w * h, |p| p.resolved.width() * p.resolved.height());
            if reuse.is_none() {
                let Ok(page) = Page::new(device, w, h, self.samples, self.memoryless) else {
                    self.pages.truncate(index);
                    break;
                };
                if index == self.pages.len() {
                    self.pages.push(page)
                } else {
                    self.pages[index] = page
                }
            }
        }
    }

    pub(super) fn encode_masks(
        &self,
        command: &ProtocolObject<dyn MTLCommandBuffer>,
        paths: &[PaintedPath],
        bindings: &InstanceBindings,
    ) -> Result<()> {
        // The shelf allocator emits monotonically increasing page numbers.
        let mut cursor = 0;
        for (page_id, page) in self.pages.iter().enumerate() {
            let encoder = page.begin(command)?;
            encoder.setRenderPipelineState(&self.mask);
            let (w, h) = (page.resolved.width() as f32, page.resolved.height() as f32);
            while cursor < paths.len() {
                let i = cursor;
                let Some(place) = self.placements[i] else {
                    cursor += 1;
                    continue;
                };
                if place.page != page_id {
                    break;
                }
                cursor += 1;
                let (mesh, scale, _) = paths[i].mesh().expect("mesh placement");
                let vertices = bindings.mesh_vertices[i].as_ref().expect("mesh upload");
                let r = place.rect;
                let shift = [
                    r.x as f32 - place.screen[0],
                    r.y as f32 - place.screen[1],
                    scale,
                    0.,
                ];
                let params = [shift, place.clip, [w, h, 0., 0.]];
                encoder.setScissorRect(r);
                // SAFETY: Point<Pixels> has C layout, matching packed_float2. The
                // uploaded slice contains this many vertices. Metal copies the
                // three float4 constants synchronously and retains the buffer.
                unsafe {
                    encoder.setVertexBuffer_offset_atIndex(
                        Some(&vertices.buffer),
                        vertices.offset,
                        0,
                    );
                    encoder.setVertexBytes_length_atIndex(
                        ptr::NonNull::from(&params).cast(),
                        mem::size_of_val(&params),
                        1,
                    );
                    encoder.drawPrimitives_vertexStart_vertexCount(
                        MTLPrimitiveType::Triangle,
                        0,
                        mesh.vertices().len(),
                    );
                }
            }
            encoder.endEncoding();
        }
        Ok(())
    }

    pub(super) fn has_mask(&self, index: usize) -> bool {
        self.placements
            .get(index)
            .is_some_and(|p| p.is_some_and(|place| place.page < self.pages.len()))
    }
    pub(super) fn needs_fallback(&self, index: usize) -> bool {
        self.placements
            .get(index)
            .is_some_and(|p| p.is_some_and(|place| place.page >= self.pages.len()))
    }
    pub(super) fn draw(
        &self,
        index: usize,
        bindings: &InstanceBindings,
        encoder: &ProtocolObject<dyn MTLRenderCommandEncoder>,
    ) {
        let p = self.placements[index].expect("visible mesh");
        let rect = [
            p.screen,
            [
                p.rect.x as f32 - p.screen[0],
                p.rect.y as f32 - p.screen[1],
                0.,
                0.,
            ],
        ];
        let paints = &bindings.path_paints;
        let slot = PathTileInputIndex::Paints as usize;
        encoder.setRenderPipelineState(&self.fill);
        // SAFETY: Rect is two float4s. Each path, including a mesh, has one
        // uploaded paint at its scene index. The four corners span the mask.
        unsafe {
            encoder.setVertexBytes_length_atIndex(
                ptr::NonNull::from(&rect).cast(),
                mem::size_of_val(&rect),
                2,
            );
            encoder.setVertexBuffer_offset_atIndex(Some(&paints.buffer), paints.offset, slot);
            encoder.setFragmentBuffer_offset_atIndex(Some(&paints.buffer), paints.offset, slot);
            encoder.setFragmentTexture_atIndex(Some(&self.pages[p.page].resolved), 0);
            encoder.drawPrimitives_vertexStart_vertexCount_instanceCount_baseInstance(
                MTLPrimitiveType::TriangleStrip,
                0,
                4,
                1,
                index,
            );
        }
    }
}
