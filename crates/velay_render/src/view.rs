use glam::{Mat4, Quat, Vec3};

use velay_core::{Camera, CameraShake, DepthOfField, Transform, World, global_transforms, look_rotation};

/// Where the picture is taken from.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct View {
    pub eye: Vec3,
    pub rotation: Quat,
    pub fov_y_deg: f32,
    /// Above 0, an orthographic view whose height shows this many world units
    /// (`Camera::ortho_height`); 0 is perspective.
    pub ortho_height: f32,
    pub near: f32,
    pub far: f32,
    /// Moves the picture across the screen without turning the camera, in normalized device
    /// units (x right, y up; 1 = half the screen). The studio uses it to centre the game in the
    /// space beside its history panel.
    pub shift: [f32; 2],
    /// The rectangle of the screen the picture is framed in, in UI units (`Camera::frame`); all
    /// zero for the whole screen.
    pub frame: [f32; 4],
    /// The lens's focus (`Camera::depth_of_field`); off unless the view is a world's camera.
    pub depth_of_field: DepthOfField,
    /// What the camera's own settings multiply the light by (`Camera::exposure`), on top of the
    /// world's `Environment::exposure`; 1 for a camera with none.
    pub exposure: f32,
}

impl View {
    pub fn look_at(eye: Vec3, target: Vec3, fov_y_deg: f32) -> View {
        View {
            eye,
            rotation: look_rotation(target - eye, Vec3::Y),
            fov_y_deg,
            ortho_height: 0.0,
            near: 0.05,
            far: 1000.0,
            shift: [0.0; 2],
            frame: [0.0; 4],
            depth_of_field: DepthOfField::default(),
            exposure: 1.0,
        }
    }

    /// What the world's own camera multiplies the light by ([`Camera::exposure`]; 1 with none). A
    /// view of the world from anywhere else needs it too, or a scene lit in real units is shown
    /// many times too bright.
    pub fn exposure_of(world: &World) -> f32 {
        world.view::<Camera>().values().iter().find(|c| c.active).map_or(1.0, |c| c.exposure())
    }

    /// The first active [`Camera`] in the world, if any.
    pub fn from_world(world: &World) -> Option<View> {
        let cams = world.view::<Camera>();
        let (e, cam) = cams.iter().find(|(_, c)| c.active)?;
        let globals = global_transforms(world);
        let m = globals.get(&e).copied().unwrap_or_else(|| world.get::<Transform>(e).unwrap_or_default().matrix());
        let (_, rot, pos) = m.to_scale_rotation_translation();
        // Shaken for the picture alone (`CameraShake`): the camera itself stays put.
        let (eye, rotation) = match world.get::<CameraShake>(e) {
            Some(s) => {
                let [x, y, z] = s.turn_deg.map(f32::to_radians);
                (pos + rot * Vec3::from_array(s.offset), rot * Quat::from_euler(glam::EulerRot::XYZ, x, y, z))
            }
            None => (pos, rot),
        };
        Some(View {
            eye,
            rotation,
            fov_y_deg: cam.fov_y(),
            ortho_height: cam.ortho_height,
            near: cam.near,
            far: cam.far,
            shift: cam.shift,
            frame: cam.frame,
            depth_of_field: cam.focus(),
            exposure: cam.exposure(),
        })
    }

    /// The world's camera. With none: a 2D world (sprites and nothing in 3D) is seen head on,
    /// a world unit per pixel at 720 pixels tall with the origin in the middle, as the usual 2D
    /// camera (`Camera.ortho_height: 720`) would show it; any other world gets a three-quarter
    /// view that frames everything.
    pub fn for_world(world: &World) -> View {
        View::from_world(world).unwrap_or_else(|| {
            let flat = !world.view::<velay_core::Sprite>().is_empty()
                && world.view::<velay_core::MeshRenderer>().is_empty()
                && world.view::<velay_core::Splat>().is_empty()
                && world.view::<velay_core::Terrain>().is_empty()
                && world.view::<velay_core::Road>().is_empty()
                && world.view::<velay_core::Cloth>().is_empty();
            if flat {
                let mut v = View::look_at(Vec3::new(0.0, 0.0, 500.0), Vec3::ZERO, 50.0);
                v.ortho_height = 720.0;
                return v;
            }
            let (lo, hi) = crate::renderer::world_bounds(world);
            let center = (lo + hi) * 0.5;
            let radius = ((hi - lo).length() * 0.5).max(1.0);
            let dir = Vec3::new(0.6, 0.45, 0.85).normalize();
            let mut eye = center + dir * radius * 2.2;
            // Not from inside a hill.
            for &t in world.view::<velay_core::Terrain>().entities() {
                if let Some(h) = velay_core::land::height_under(world, t, eye) {
                    eye.y = eye.y.max(h + 2.0 + radius * 0.2);
                }
            }
            View::look_at(eye, center, 45.0)
        })
    }

    /// The middle of everything drawable in `world`: what the framing view looks at, and what
    /// a free camera should turn around.
    pub fn center_of(world: &World) -> Vec3 {
        let (lo, hi) = crate::renderer::world_bounds(world);
        (lo + hi) * 0.5
    }

    /// An eye's view from its asymmetric frustum, as OpenXR and CompositorServices give it:
    /// tangents of the left, right, up and down edges (left and down negative). It is a symmetric
    /// frustum with the lens shifted, which is exact when the target's aspect matches the
    /// tangents' width over height (as eye textures do).
    pub fn from_tangents(eye: Vec3, rotation: Quat, tangents: [f32; 4], near: f32, far: f32) -> View {
        let [l, r, u, d] = tangents;
        let (half_w, half_h) = ((r - l) * 0.5, (u - d) * 0.5);
        let (cx, cy) = ((r + l) * 0.5, (u + d) * 0.5);
        View {
            eye,
            rotation,
            fov_y_deg: (2.0 * half_h.max(1e-4).atan()).to_degrees(),
            ortho_height: 0.0,
            near,
            far,
            shift: [-cx / half_w.max(1e-4), -cy / half_h.max(1e-4)],
            frame: [0.0; 4],
            depth_of_field: DepthOfField::default(),
            exposure: 1.0,
        }
    }

    pub fn view_matrix(&self) -> Mat4 {
        Mat4::from_rotation_translation(self.rotation, self.eye).inverse()
    }

    pub fn proj_matrix(&self, aspect: f32) -> Mat4 {
        velay_core::projection(self.fov_y_deg, self.ortho_height, self.shift, self.frame, self.near, self.far, aspect)
    }

    /// Whether the view is orthographic.
    pub fn is_ortho(&self) -> bool {
        self.ortho_height > 0.0
    }

    /// Where a world point lands in a `width` x `height` capture of this view, in pixels from
    /// the top-left (x right, y down), or `None` behind the camera. The same projection the
    /// renderer and [`crate::IdBuffer`] use, so `id_at(x as u32, y as u32)` reads that point.
    pub fn project(&self, width: u32, height: u32, point: Vec3) -> Option<glam::Vec2> {
        let vp = self.proj_matrix(width.max(1) as f32 / height.max(1) as f32) * self.view_matrix();
        let c = vp * point.extend(1.0);
        if c.w <= 0.0 {
            return None;
        }
        let ndc = c.truncate() / c.w;
        Some(glam::Vec2::new((ndc.x * 0.5 + 0.5) * width as f32, (0.5 - ndc.y * 0.5) * height as f32))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_view_from_elsewhere_can_take_the_worlds_own_exposure() {
        let mut w = World::new();
        assert_eq!(View::exposure_of(&w), 1.0);
        let cine = velay_core::Cine { expose: true, ..Default::default() };
        let camera = Camera { cine: Some(cine), ..Default::default() };
        let want = camera.exposure();
        let e = w.spawn();
        w.insert(e, camera);
        assert!(want != 1.0 && View::exposure_of(&w) == want);
        w.view_mut::<Camera>().get_mut(e).unwrap().active = false;
        assert_eq!(View::exposure_of(&w), 1.0);
    }

    /// An orthographic view 720 units tall on a 1280x720 target is one unit per pixel, +Y up,
    /// at any depth; a framed one centres on its frame and spans the frame's shorter side.
    #[test]
    fn ortho_is_a_unit_per_pixel() {
        let mut v = View::look_at(Vec3::new(100.0, 50.0, 10.0), Vec3::new(100.0, 50.0, 0.0), 50.0);
        v.ortho_height = 720.0;
        for z in [0.0, -300.0] {
            let p = v.project(1280, 720, Vec3::new(100.0, 50.0, z)).unwrap();
            assert!((p - glam::Vec2::new(640.0, 360.0)).length() < 1e-2, "{p:?}");
            let p = v.project(1280, 720, Vec3::new(110.0, 70.0, z)).unwrap();
            assert!((p - glam::Vec2::new(650.0, 340.0)).length() < 1e-2, "{p:?}");
        }
        // A 400-unit square frame at the left: its centre is the camera's, 200 units span it.
        v.ortho_height = 200.0;
        v.frame = [0.0, 160.0, 400.0, 400.0];
        let p = v.project(1280, 720, Vec3::new(100.0, 50.0, 0.0)).unwrap();
        assert!((p - glam::Vec2::new(200.0, 360.0)).length() < 1e-2, "{p:?}");
        let p = v.project(1280, 720, Vec3::new(200.0, 50.0, 0.0)).unwrap();
        assert!((p - glam::Vec2::new(400.0, 360.0)).length() < 1e-2, "{p:?}");
    }

    /// Points on an asymmetric eye frustum's edges land on the target's edges.
    #[test]
    fn tangent_frusta_are_exact() {
        let (l, r, u, d) = (-1.1f32, 0.8, 0.9, -1.2);
        let v = View::from_tangents(Vec3::ZERO, Quat::IDENTITY, [l, r, u, d], 0.05, 100.0);
        // A target with the tangents' aspect: (r - l) / (u - d).
        let (w, h) = (380u32, 420u32);
        let at = |tx: f32, ty: f32| v.project(w, h, Vec3::new(tx * 3.0, ty * 3.0, -3.0)).unwrap();
        let (left_top, right_bottom) = (at(l, u), at(r, d));
        assert!(left_top.x.abs() < 0.5 && left_top.y.abs() < 0.5, "{left_top:?}");
        assert!((right_bottom.x - w as f32).abs() < 0.5 && (right_bottom.y - h as f32).abs() < 0.5, "{right_bottom:?}");
    }
}
