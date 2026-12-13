use gpui::PaintedPath;
use gpui_util::collections::FxHashMap;

const PAGE_SIDE: u32 = 4096;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum Source {
    Tiled,
    Hidden,
    Page(usize),
}

// One entry per scene path, indexed exactly like PathPaint in both shaders.
#[repr(C)]
#[derive(Clone, Copy, Default)]
pub(super) struct Instance {
    pub screen: [f32; 4],
    pub clip: [f32; 4],
    pub offset: [f32; 2],
    pub page_size: [f32; 2],
    pub scale: f32,
    pub first: u32,
}

#[derive(Default)]
pub(super) struct Layout {
    pub sources: Vec<Source>,
    pub instances: Vec<Instance>,
    pub dimensions: Vec<[u32; 2]>,
    pub uploads: Vec<usize>,
    offsets: FxHashMap<usize, u32>,
}

impl Layout {
    /// Pack only visible rectangles in scene order. Adjacent paths on one
    /// page can be composited together without crossing an ordinary path.
    pub(super) fn pack(&mut self, paths: &[PaintedPath], width: u32, height: u32) {
        self.dimensions.clear();
        self.sources.clear();
        self.instances.clear();
        self.sources.resize(paths.len(), Source::Tiled);
        self.instances.resize(paths.len(), Instance::default());
        let (mut x, mut y, mut row) = (0, 0, 0);
        let mut limit = [PAGE_SIDE; 2];
        for (i, path) in paths.iter().enumerate() {
            let Some((_, scale, paint)) = path.mesh() else {
                continue;
            };
            let b = paint.bounds;
            let c = paint.content_mask.bounds;
            let left = b.origin.x.0.max(c.origin.x.0).max(0.);
            let top = b.origin.y.0.max(c.origin.y.0).max(0.);
            let right = b.right().0.min(c.right().0).min(width as f32);
            let bottom = b.bottom().0.min(c.bottom().0).min(height as f32);
            if !(left < right && top < bottom) {
                self.sources[i] = Source::Hidden;
                continue;
            }
            let screen = [left.floor(), top.floor(), right.ceil(), bottom.ceil()];
            let w = (screen[2] - screen[0]) as u32;
            let h = (screen[3] - screen[1]) as u32;
            if x + w > limit[0] {
                x = 0;
                y += row;
                row = 0;
            }
            if self.dimensions.is_empty() || w > limit[0] || y + h > limit[1] {
                limit = [PAGE_SIDE.max(w), PAGE_SIDE.max(h)];
                self.dimensions.push([0, 0]);
                (x, y, row) = (0, 0, 0);
            }
            let page = self.dimensions.len() - 1;
            self.sources[i] = Source::Page(page);
            self.instances[i] = Instance {
                screen,
                clip: [left, top, right, bottom],
                offset: [x as f32 - screen[0], y as f32 - screen[1]],
                scale,
                ..Instance::default()
            };
            x += w;
            row = row.max(h);
            let size = &mut self.dimensions[page];
            *size = [size[0].max(x), size[1].max(y + row)];
        }
    }

    /// Missing pages go through the original tiler. All referenced vertex
    /// arrays stay alive in the scene until the last upload has completed.
    pub(super) fn assign(
        &mut self,
        paths: &[PaintedPath],
        page_size: impl Fn(usize) -> Option<[u32; 2]>,
    ) -> usize {
        self.uploads.clear();
        self.offsets.clear();
        let mut count = 0;
        for (i, source) in self.sources.iter_mut().enumerate() {
            let Source::Page(page) = *source else {
                continue;
            };
            let Some(size) = page_size(page) else {
                *source = Source::Tiled;
                continue;
            };
            let vertices = paths[i].mesh().expect("placed mesh").0.vertices();
            let instance = &mut self.instances[i];
            instance.page_size = size.map(|n| n as f32);
            instance.first = *self
                .offsets
                .entry(vertices.as_ptr().addr())
                .or_insert_with(|| {
                    self.uploads.push(i);
                    let start = count;
                    count += vertices.len();
                    start as u32
                });
        }
        count
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use gpui::{Bounds, ContentMask, TriangleMesh, point, px, rgb};

    fn triangle(width: f32, height: f32) -> PaintedPath {
        let a = point(px(0.), px(0.));
        let b = point(px(width), px(height));
        let mesh = TriangleMesh::new(vec![a, point(b.x, a.y), b]).unwrap();
        let clip = ContentMask {
            bounds: Bounds::from_corners(a, b),
        };
        PaintedPath::from_mesh(&mesh, 1., clip, rgb(0xffffff).into())
    }

    #[test]
    fn clipped_replays_share_one_upload_and_keep_separate_masks() {
        let p = |x, y| point(px(x), px(y));
        let path = triangle(20., 18.);
        let mesh = path.mesh().unwrap().0;
        let clip = ContentMask {
            bounds: Bounds::from_corners(p(1.25, 2.25), p(6.25, 10.)),
        };
        let zoom = PaintedPath::from_mesh(mesh, 2., clip, rgb(0).into());
        let off = ContentMask {
            bounds: Bounds::from_corners(p(30., 30.), p(32., 32.)),
        };
        let hidden = PaintedPath::from_mesh(mesh, 1., off, rgb(0).into());
        let paths = [zoom, path.tiled(), path, hidden];
        let mut layout = Layout::default();
        layout.pack(&paths, 16, 16);
        assert_eq!(
            layout.sources,
            [
                Source::Page(0),
                Source::Tiled,
                Source::Page(0),
                Source::Hidden
            ]
        );
        assert_eq!(layout.dimensions, [[27, 16]]);
        assert_eq!(layout.assign(&paths, |_| Some([64, 64])), 3);
        assert_eq!(layout.uploads, [0]);
        assert_eq!(layout.instances[0].screen, [2., 4., 13., 16.]);
        assert_eq!(layout.instances[0].clip, [2.5, 4.5, 12.5, 16.]);
        assert_eq!(layout.instances[0].offset, [-2., -4.]);
        assert_eq!(layout.instances[2].offset, [11., 0.]);
        assert_eq!(layout.instances[2].first, 0);
        assert_eq!(layout.instances[2].scale, 1.);
        assert_eq!(layout.instances[0].scale, 2.);
    }

    #[test]
    fn unavailable_page_only_tiles_its_own_paths_and_next_frame_restarts() {
        let full = triangle(4096., 4096.);
        let paths = [full, triangle(16., 16.)];
        let mut layout = Layout::default();
        layout.pack(&paths, 4096, 4096);
        assert_eq!(layout.dimensions, [[4096, 4096], [16, 16]]);
        assert_eq!(
            layout.assign(&paths, |page| (page == 0).then_some([4096, 4096])),
            3
        );
        assert_eq!(layout.sources, [Source::Page(0), Source::Tiled]);
        layout.pack(&paths, 32, 16);
        assert_eq!(layout.dimensions, [[48, 16]]);
        assert_eq!(layout.assign(&paths, |_| Some([64, 64])), 6);
        assert_eq!(layout.instances[1].first, 3);
        assert_eq!(layout.sources, [Source::Page(0), Source::Page(0)]);
    }
}
