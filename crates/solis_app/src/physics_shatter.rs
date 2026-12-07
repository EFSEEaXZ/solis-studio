//! Fracture on impact: contact impulses per body and the swap of a body for its shards.

use std::collections::BTreeMap;

use solis_core::glam::Vec3;
use solis_core::graph::SceneGraph;
use solis_phys::{BodyDesc, BodyHandle};

use super::{Binding, PhysicsSim, BURST, MAX_BURST};
use crate::physics_build::add_shard_nodes;

impl PhysicsSim {
    /// Normal impulse and impulse-weighted contact point per body from the last step.
    pub(super) fn impacts(&self) -> BTreeMap<BodyHandle, (f32, Vec3)> {
        let mut out: BTreeMap<BodyHandle, (f32, Vec3)> = BTreeMap::new();
        for m in self.world.manifolds() {
            for p in &m.points {
                let j = p.normal_impulse.max(0.0);
                for h in [m.a, m.b] {
                    let e = out.entry(h).or_insert((0.0, Vec3::ZERO));
                    e.0 += j;
                    e.1 += p.point * j;
                }
            }
        }
        out
    }

    pub(super) fn check_impacts(&mut self, g: &mut SceneGraph) {
        if !self.bindings.iter().any(|b| b.fracture.is_some()) {
            return;
        }
        let hits = self.impacts();
        let breaking: Vec<(usize, f32, Vec3)> = self
            .bindings
            .iter()
            .enumerate()
            .filter_map(|(i, b)| {
                let f = b.fracture.as_ref()?;
                let &(j, wp) = hits.get(&b.body)?;
                (j > f.threshold).then(|| (i, j, wp / j.max(1e-9)))
            })
            .collect();
        for (bi, j, contact) in breaking {
            self.shatter(g, bi, j, contact);
        }
    }

    /// Swaps the body of binding `bi` for its shards (they inherit the rigid velocity
    /// field at their centroids plus an outward burst away from the contact point).
    fn shatter(&mut self, g: &mut SceneGraph, bi: usize, impulse: f32, contact: Vec3) {
        let Some(b) = self.bindings.get_mut(bi) else {
            return;
        };
        let Some(fr) = b.fracture.take() else {
            return;
        };
        let (h, node, offset) = (b.body, b.node, b.offset);
        let followers = b.followers.clone();
        let Some(body) = self.world.body(h).cloned() else {
            return;
        };
        let Some(src) = g.nodes.get(node).cloned() else {
            return;
        };
        for i in std::iter::once(node).chain(followers) {
            if let Some(n) = g.nodes.get_mut(i) {
                n.visible = false;
            }
        }
        if let Some(slot) = self.world.body_mut(h) {
            *slot = BodyDesc::sphere(1e-3)
                .position(Vec3::new(0.0, 1.0e4, 0.0))
                .fixed(true)
                .build();
        }
        let mass = if body.inv_mass > 0.0 {
            1.0 / body.inv_mass
        } else {
            1.0
        };
        let total: f32 = fr.shards.iter().map(|s| s.volume).sum::<f32>().max(1e-12);
        let burst = (BURST * impulse / mass).min(MAX_BURST);
        let origin = body.pos - body.rot * offset;
        for (i, sh) in fr.shards.iter().enumerate() {
            let p = origin + body.rot * sh.centroid;
            let away = p - contact;
            let dir = Vec3::new(away.x, 0.3 * away.y.max(0.0), away.z).normalize_or(Vec3::Y);
            let v = body.lin_vel + body.ang_vel.cross(p - body.pos) + dir * burst;
            let m = mass * sh.volume / total;
            let (outer, cut) = add_shard_nodes(g, &src, sh, i, p, body.rot, m);
            let Some(outer) = outer else {
                continue;
            };
            let nb = BodyDesc::convex(sh.hull.clone())
                .position(p)
                .rotation(body.rot)
                .velocity(v)
                .angular_velocity(body.ang_vel)
                .mass(m.max(1e-4))
                .friction(src.physics.friction)
                .restitution(src.physics.restitution)
                .damping(0.01, 0.05)
                .build();
            let offset = nb.rot.inverse() * (nb.pos - p);
            let handle = self.world.add(nb);
            self.bindings.push(Binding {
                node: outer,
                name: format!("{}.shard.{i:03}", src.name),
                body: handle,
                offset,
                dynamic: true,
                followers: cut.into_iter().collect(),
                fracture: None,
            });
        }
        self.stats.fractures += 1;
        self.stats.bodies = self.world.bodies.len();
        self.topology = true;
    }
}
