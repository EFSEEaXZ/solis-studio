//! IK posing, Foot-Lock game clip pack baking, attachment socket management,
//! multi-hull collision proxy generation and full prefab `.glb` export on [`Editor`].

use std::path::Path;

use solis_core::glam::Vec3;
use solis_core::graph::Transform;
use solis_gamedev::{export_game_prefab_glb, GamePrefabInput, PrefabAttachment};
use solis_phys::{
    generate_collision_proxies, CollisionProxy, DecomposeConfig, DecomposeStats, TriMesh,
};
use solis_rig::{
    clamp_pose_to_ground, decompose_matrix_to_transform, generate_game_clip, skin_mesh_with_morphs,
    solve_fabrik, solve_two_bone_ik, AttachmentSocket, FabrikParams, FootLockConfig, GameClip,
    IkResult, JointConstraint, Pose, TwoBoneIkParams,
};

use super::rig::{RigAsset, SocketAttachment};
use super::Editor;

impl Editor {
    /// Updates the world `Transform` of every scene node attached to a socket on `rig_node`.
    /// Returns `true` if at least one child node's transform changed.
    pub(crate) fn apply_socket_transforms_for(
        &mut self,
        rig_node: usize,
        asset: &RigAsset,
        pose: &Pose,
    ) -> bool {
        if asset.attachments.is_empty() || rig_node >= self.graph.nodes.len() {
            return false;
        }
        let rig_world = self.graph.nodes[rig_node].transform.matrix();
        let world_joints = asset.skeleton.world_pose_transforms(pose);
        let mut changed = false;

        for att in &asset.attachments {
            if att.child_node == rig_node || att.child_node >= self.graph.nodes.len() {
                continue;
            }
            let Some(sock) = asset.sockets.iter().find(|s| s.name == att.socket_name) else {
                continue;
            };
            let Some(world_m) = sock.world_matrix(&world_joints, rig_world) else {
                continue;
            };
            let next = decompose_matrix_to_transform(world_m);
            let cur = &mut self.graph.nodes[att.child_node].transform;
            let pos_diff = (cur.position - next.position).length_squared();
            let rot_diff = (cur.rotation_deg - next.rotation_deg).length_squared();
            let scl_diff = (cur.scale - next.scale).length_squared();
            if pos_diff > 1e-10 || rot_diff > 1e-6 || scl_diff > 1e-10 {
                *cur = next;
                changed = true;
            }
        }
        changed
    }

    /// Converts a world-space ground height `world_ground_y` into `node`'s local rig space.
    pub(crate) fn local_ground_y(&self, node: usize, world_ground_y: f32) -> f32 {
        let Some(n) = self.graph.nodes.get(node) else {
            return world_ground_y;
        };
        let sy = n.transform.clamped_scale().y;
        (world_ground_y - n.transform.position.y) / sy
    }

    /// Re-syncs all socket-attached child transforms across the scene (e.g. after moving a rig).
    pub(crate) fn sync_all_socket_attachments(&mut self) -> bool {
        let mut any_changed = false;
        for i in 0..self.graph.nodes.len() {
            let Some(asset) = self.rig_asset(i).cloned() else {
                continue;
            };
            if asset.attachments.is_empty() {
                continue;
            }
            let pose = asset.effective_pose(
                self.rig.foot_lock,
                self.local_ground_y(i, self.rig.ground_y),
            );
            if self.apply_socket_transforms_for(i, &asset, &pose) {
                any_changed = true;
            }
        }
        if any_changed {
            self.geometry_dirty = true;
            self.pick = None;
        }
        any_changed
    }

    fn apply_ik_pose(
        &mut self,
        node: usize,
        mut asset: RigAsset,
        mut pose: Pose,
        clamp_ground: bool,
        ground_y: f32,
    ) -> Result<(), String> {
        if clamp_ground {
            let _ = clamp_pose_to_ground(
                &asset.skeleton,
                &mut pose,
                &FootLockConfig {
                    ground_y,
                    ..Default::default()
                },
            );
        }
        asset.custom_pose = Some(pose.clone());
        let rest = self
            .graph
            .meshes
            .get(asset.rest_mesh)
            .ok_or_else(|| "rest mesh missing".to_owned())?
            .clone();
        let mesh = if let Some(w) = &asset.weights {
            let mw = asset.effective_morph_weights();
            skin_mesh_with_morphs(
                &rest,
                asset.morphs.as_ref(),
                mw.as_deref(),
                &asset.skeleton,
                w,
                &pose,
                asset.skin_mode,
            )?
        } else if let Some(ms) = &asset.morphs {
            let mw = asset.effective_morph_weights();
            ms.apply_to_mesh(&rest, mw.as_deref())?
        } else {
            rest
        };
        self.commit_rig_update(node, mesh, asset);
        Ok(())
    }

    /// Solves analytical 2-Bone IK on `node`'s current pose (`target`/`pole_target` in world space).
    /// One undo step.
    #[allow(clippy::too_many_arguments)]
    pub fn solve_rig_two_bone_ik(
        &mut self,
        node: usize,
        upper: usize,
        mid: usize,
        end: usize,
        target: Vec3,
        pole_target: Option<Vec3>,
        default_bend_dir: Vec3,
        weight: f32,
        clamp_ground: bool,
        ground_y: f32,
    ) -> Result<IkResult, String> {
        let world_xform = self
            .graph
            .nodes
            .get(node)
            .ok_or_else(|| format!("no node {node}"))?
            .transform
            .matrix();
        let inv = world_xform.inverse();
        let local_target = inv.transform_point3(target);
        let local_pole = pole_target.map(|p| inv.transform_point3(p));
        let local_gy = self.local_ground_y(node, ground_y);

        let asset = self
            .rig_asset(node)
            .ok_or_else(|| "node has no rig".to_owned())?
            .clone();
        let mut pose = asset.effective_pose(false, local_gy);
        let mut res = solve_two_bone_ik(
            &asset.skeleton,
            &mut pose,
            &TwoBoneIkParams {
                upper,
                mid,
                end,
                target: local_target,
                pole_target: local_pole,
                default_bend_dir,
                weight,
            },
        )?;
        self.apply_ik_pose(node, asset, pose, clamp_ground, local_gy)?;
        res.end_pos = world_xform.transform_point3(res.end_pos);
        res.error = (res.end_pos - target).length();
        Ok(res)
    }

    /// Solves constrained FABRIK chain IK on `node`'s current pose (`target` in world space).
    /// One undo step.
    #[allow(clippy::too_many_arguments)]
    pub fn solve_rig_fabrik(
        &mut self,
        node: usize,
        chain: &[usize],
        target: Vec3,
        constraints: &[JointConstraint],
        tolerance: f32,
        max_iterations: usize,
        weight: f32,
        clamp_ground: bool,
        ground_y: f32,
    ) -> Result<IkResult, String> {
        let world_xform = self
            .graph
            .nodes
            .get(node)
            .ok_or_else(|| format!("no node {node}"))?
            .transform
            .matrix();
        let inv = world_xform.inverse();
        let local_target = inv.transform_point3(target);
        let local_gy = self.local_ground_y(node, ground_y);

        let asset = self
            .rig_asset(node)
            .ok_or_else(|| "node has no rig".to_owned())?
            .clone();
        let mut pose = asset.effective_pose(false, local_gy);
        let mut res = solve_fabrik(
            &asset.skeleton,
            &mut pose,
            &FabrikParams {
                chain,
                target: local_target,
                constraints,
                tolerance,
                max_iterations,
                weight,
            },
        )?;
        self.apply_ik_pose(node, asset, pose, clamp_ground, local_gy)?;
        res.end_pos = world_xform.transform_point3(res.end_pos);
        res.error = (res.end_pos - target).length();
        Ok(res)
    }

    /// Adds or replaces a named attachment socket on `node`'s skeleton. One undo step.
    pub fn add_rig_socket(
        &mut self,
        node: usize,
        name: &str,
        joint: usize,
        local_offset: Transform,
    ) -> Result<usize, String> {
        let trimmed = name.trim();
        if trimmed.is_empty() {
            return Err("socket name must not be empty".to_owned());
        }
        let mut asset = self
            .rig_asset(node)
            .ok_or_else(|| "node has no rig".to_owned())?
            .clone();
        if joint >= asset.skeleton.joints.len() {
            return Err(format!("joint {joint} out of range"));
        }
        let sock = AttachmentSocket {
            name: trimmed.to_owned(),
            joint,
            local_offset,
        };
        let idx = if let Some(existing) = asset.sockets.iter().position(|s| s.name == trimmed) {
            asset.sockets[existing] = sock;
            existing
        } else {
            asset.sockets.push(sock);
            asset.sockets.len() - 1
        };
        let cur_mesh = self
            .graph
            .meshes
            .get(self.graph.nodes[node].mesh)
            .ok_or_else(|| "node mesh missing".to_owned())?
            .clone();
        self.commit_rig_update(node, cur_mesh, asset);
        Ok(idx)
    }

    /// Attaches scene node `child_node` to `socket_name` on `rig_node` and snaps its world
    /// transform immediately. One undo step.
    pub fn attach_to_rig_socket(
        &mut self,
        rig_node: usize,
        socket_name: &str,
        child_node: usize,
        local_offset: Option<Transform>,
    ) -> Result<(), String> {
        if rig_node == child_node {
            return Err("cannot attach a node to its own socket".to_owned());
        }
        if child_node >= self.graph.nodes.len() {
            return Err(format!("no child node {child_node}"));
        }
        let mut asset = self
            .rig_asset(rig_node)
            .ok_or_else(|| "node has no rig".to_owned())?
            .clone();
        let sock = asset
            .sockets
            .iter_mut()
            .find(|s| s.name == socket_name)
            .ok_or_else(|| format!("no socket named '{socket_name}'"))?;
        if let Some(off) = local_offset {
            sock.local_offset = off;
        }

        // Remove any prior attachment of the same child or same socket.
        asset
            .attachments
            .retain(|a| a.socket_name != socket_name && a.child_node != child_node);
        asset.attachments.push(SocketAttachment {
            socket_name: socket_name.to_owned(),
            child_node,
        });

        let before = self.graph.edit_state();
        let cur_mesh = self
            .graph
            .meshes
            .get(self.graph.nodes[rig_node].mesh)
            .ok_or_else(|| "node mesh missing".to_owned())?
            .clone();
        self.commit_rig_update_with_before(rig_node, before, cur_mesh, asset);
        Ok(())
    }

    /// Detaches a scene node from `socket_name` on `rig_node`. One undo step.
    pub fn detach_rig_socket(
        &mut self,
        rig_node: usize,
        socket_name: &str,
    ) -> Result<bool, String> {
        let mut asset = self
            .rig_asset(rig_node)
            .ok_or_else(|| "node has no rig".to_owned())?
            .clone();
        let before_len = asset.attachments.len();
        asset.attachments.retain(|a| a.socket_name != socket_name);
        if asset.attachments.len() == before_len {
            return Ok(false);
        }
        let cur_mesh = self
            .graph
            .meshes
            .get(self.graph.nodes[rig_node].mesh)
            .ok_or_else(|| "node mesh missing".to_owned())?
            .clone();
        self.commit_rig_update(rig_node, cur_mesh, asset);
        Ok(true)
    }

    /// Bakes the IK game animation pack (`Run`, `Jump`, `AttackSlash`, `HitReact`, `Death`)
    /// with optional Foot-Locking into FK keyframes on `node`. One undo step.
    pub fn bake_rig_game_pack(
        &mut self,
        node: usize,
        kinds: &[GameClip],
        foot_lock: bool,
        ground_y: f32,
    ) -> Result<Vec<String>, String> {
        let mut asset = self
            .rig_asset(node)
            .ok_or_else(|| "node has no rig".to_owned())?
            .clone();
        let list = if kinds.is_empty() {
            &GameClip::ALL[..]
        } else {
            kinds
        };
        let local_gy = self.local_ground_y(node, ground_y);
        let mut first_new = None;
        let mut baked_names = Vec::with_capacity(list.len());
        for &kind in list {
            let clip = generate_game_clip(&asset.skeleton, kind, foot_lock, local_gy);
            baked_names.push(clip.name.clone());
            let idx = if let Some(existing) = asset.clips.iter().position(|c| c.name == clip.name) {
                asset.clips[existing] = clip;
                existing
            } else {
                asset.clips.push(clip);
                asset.clips.len() - 1
            };
            if first_new.is_none() {
                first_new = Some(idx);
            }
        }
        if let Some(i) = first_new {
            asset.active_clip = i;
        }
        asset.custom_pose = None;
        asset.time = 0.0;
        self.rig.foot_lock = foot_lock;
        self.rig.ground_y = ground_y;

        let rest = self
            .graph
            .meshes
            .get(asset.rest_mesh)
            .ok_or_else(|| "rest mesh missing".to_owned())?
            .clone();
        let mesh = if let Some(w) = &asset.weights {
            let pose = asset.effective_pose(foot_lock, local_gy);
            let mw = asset.effective_morph_weights();
            skin_mesh_with_morphs(
                &rest,
                asset.morphs.as_ref(),
                mw.as_deref(),
                &asset.skeleton,
                w,
                &pose,
                asset.skin_mode,
            )?
        } else if let Some(ms) = &asset.morphs {
            let mw = asset.effective_morph_weights();
            ms.apply_to_mesh(&rest, mw.as_deref())?
        } else {
            rest
        };
        self.commit_rig_update(node, mesh, asset);
        Ok(baked_names)
    }

    /// Collision proxies attached to `node`'s current mesh slot, if any.
    pub fn node_colliders(&self, node: usize) -> Option<&[CollisionProxy]> {
        let slot = self.graph.nodes.get(node)?.mesh;
        self.gamedev.colliders.get(&slot).map(Vec::as_slice)
    }

    /// Generates `Box`, `Capsule`, `ConvexHull` or `MultiHull` collision proxies on `node`.
    /// One undo step.
    pub fn generate_node_colliders(
        &mut self,
        node: usize,
        cfg: &DecomposeConfig,
    ) -> Result<DecomposeStats, String> {
        let n = self
            .graph
            .nodes
            .get(node)
            .ok_or_else(|| format!("no node {node}"))?
            .clone();
        let source_slot = self.rig.assets.get(&n.mesh).map_or(n.mesh, |a| a.rest_mesh);
        let src_mesh = self
            .graph
            .meshes
            .get(source_slot)
            .ok_or_else(|| "node uses a missing mesh".to_owned())?
            .clone();
        let tm = TriMesh::new(src_mesh.positions.clone(), src_mesh.indices.clone());
        let (proxies, stats) = generate_collision_proxies(&n.name, &tm, cfg)?;

        let cur_mesh = self
            .graph
            .meshes
            .get(n.mesh)
            .ok_or_else(|| "node uses a missing mesh".to_owned())?
            .clone();
        let before = self.graph.edit_state();
        let rig_asset = self.rig.assets.get(&n.mesh).cloned();
        let high_src = self.gamedev.high_source.get(&n.mesh).copied();
        let baked_maps = self.gamedev.baked_by_mesh.get(&n.mesh).cloned();
        let paint_masks: Vec<(usize, solis_gamedev::PaintMask)> = self
            .smart_tex
            .paint_masks
            .iter()
            .filter(|(&(ms, _), _)| ms == n.mesh)
            .map(|(&(_, li), m)| (li, m.clone()))
            .collect();

        self.graph.meshes.push(cur_mesh);
        self.mesh_csg.resize(self.graph.meshes.len(), None);
        let new_slot = self.graph.meshes.len() - 1;
        self.gamedev.colliders.insert(new_slot, proxies);
        if let Some(a) = rig_asset {
            self.rig.assets.insert(new_slot, a);
        }
        if let Some(h) = high_src {
            self.gamedev.high_source.insert(new_slot, h);
        }
        if let Some(b) = baked_maps {
            self.gamedev.baked_by_mesh.insert(new_slot, b);
        }
        for (li, m) in paint_masks {
            self.smart_tex.paint_masks.insert((new_slot, li), m);
        }
        self.graph.nodes[node].mesh = new_slot;
        self.gamedev.last_colliders = Some(stats);
        self.commit_step(before);
        Ok(stats)
    }

    /// Exports `node` as a full game-ready prefab `.glb` (mesh + PBR maps + multi-clip
    /// animations + joint sockets + attached props + `-colonly` collision proxies).
    pub fn export_game_prefab(
        &self,
        node: usize,
        path: &Path,
        include_colliders: bool,
        include_sockets: bool,
        include_attachments: bool,
        aspect: f32,
    ) -> Result<usize, String> {
        let n = self
            .graph
            .nodes
            .get(node)
            .ok_or_else(|| format!("no node {node}"))?;
        let mat = self
            .graph
            .materials
            .get(n.material as usize)
            .ok_or_else(|| "node has no material".to_owned())?;
        let asset = self.rig.assets.get(&n.mesh);
        let export_mesh = match asset {
            Some(a) => self
                .graph
                .meshes
                .get(a.rest_mesh)
                .ok_or_else(|| "rest mesh missing".to_owned())?,
            None => self
                .graph
                .meshes
                .get(n.mesh)
                .ok_or_else(|| "node uses a missing mesh".to_owned())?,
        };
        let empty_clips = Vec::new();
        let empty_sockets = Vec::new();
        let mut attachments = Vec::new();
        if include_sockets && include_attachments {
            if let Some(a) = asset {
                for att in &a.attachments {
                    if let Some(cn) = self.graph.nodes.get(att.child_node).filter(|n| n.visible) {
                        if let (Some(cm), Some(cmat)) = (
                            self.graph.meshes.get(cn.mesh),
                            self.graph.materials.get(cn.material as usize),
                        ) {
                            attachments.push(PrefabAttachment {
                                socket_name: att.socket_name.clone(),
                                mesh: cm,
                                material: cmat,
                                local_offset: Transform::default(),
                            });
                        }
                    }
                }
            }
        }
        let colliders = if include_colliders {
            self.node_colliders(node).unwrap_or(&[])
        } else {
            &[]
        };

        if let Some(parent) = path.parent().filter(|p| !p.as_os_str().is_empty()) {
            std::fs::create_dir_all(parent)
                .map_err(|e| format!("cannot create {}: {e}", parent.display()))?;
        }
        let bytes = export_game_prefab_glb(&GamePrefabInput {
            mesh: export_mesh,
            material: mat,
            textures: &self.graph.textures,
            skeleton: asset.map(|a| &a.skeleton),
            weights: asset.and_then(|a| a.weights.as_ref()),
            morphs: asset.and_then(|a| a.morphs.as_ref()),
            clips: asset.map_or(&empty_clips[..], |a| a.clips.as_slice()),
            sockets: if include_sockets {
                asset.map_or(&empty_sockets[..], |a| a.sockets.as_slice())
            } else {
                &empty_sockets[..]
            },
            attachments: &attachments,
            colliders,
            transform: Transform::default(),
            camera: Some((&self.graph.camera, aspect)),
        })?;
        std::fs::write(path, &bytes).map_err(|e| format!("{}: {e}", path.display()))?;
        Ok(bytes.len())
    }
}
