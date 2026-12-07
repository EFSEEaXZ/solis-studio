//! Compact binary form of a volume (stored base64 in `.solis` v5):
//! `"SSV1"`, voxel f32, brick count u32, then per brick its key (3 x i32) and a tag:
//! 0 = 512 distances quantised to i16 (d / clamp * 32767), 1 = solid interior (all -clamp).
//! All little endian; bricks in key order, so equal volumes give equal bytes.

use crate::volume::{BrickData, Volume, BRICK_LEN};

const MAGIC: &[u8; 4] = b"SSV1";
const Q: f32 = 32767.0;

struct Reader<'a> {
    b: &'a [u8],
    at: usize,
}

impl Reader<'_> {
    fn take<const N: usize>(&mut self) -> Result<[u8; N], String> {
        let s = self
            .b
            .get(self.at..self.at + N)
            .ok_or("truncated sculpt volume")?;
        self.at += N;
        s.try_into()
            .map_err(|_| "truncated sculpt volume".to_owned())
    }
}

impl Volume {
    pub fn to_bytes(&self) -> Vec<u8> {
        let c = self.clamp_dist();
        let mut out = Vec::with_capacity(12 + self.bricks.len() * (13 + BRICK_LEN * 2));
        out.extend_from_slice(MAGIC);
        out.extend_from_slice(&self.voxel.to_le_bytes());
        out.extend_from_slice(&(self.bricks.len() as u32).to_le_bytes());
        for (k, data) in &self.bricks {
            for v in k {
                out.extend_from_slice(&v.to_le_bytes());
            }
            if data.iter().all(|&d| d <= -c) {
                out.push(1);
                continue;
            }
            out.push(0);
            for &d in data.iter() {
                let q = (d / c * Q).round().clamp(-Q, Q) as i16;
                out.extend_from_slice(&q.to_le_bytes());
            }
        }
        out
    }

    pub fn from_bytes(b: &[u8]) -> Result<Self, String> {
        let mut r = Reader { b, at: 0 };
        if &r.take::<4>()? != MAGIC {
            return Err("not a sculpt volume".to_owned());
        }
        let voxel = f32::from_le_bytes(r.take()?);
        if !(voxel.is_finite() && voxel > 0.0) {
            return Err("invalid voxel size".to_owned());
        }
        let n = u32::from_le_bytes(r.take()?) as usize;
        let mut vol = Volume::new(voxel);
        let c = vol.clamp_dist();
        for _ in 0..n {
            let mut key = [0i32; 3];
            for v in &mut key {
                *v = i32::from_le_bytes(r.take()?);
            }
            let data: BrickData = match r.take::<1>()?[0] {
                1 => vec![-c; BRICK_LEN].into_boxed_slice(),
                0 => (0..BRICK_LEN)
                    .map(|_| {
                        r.take::<2>()
                            .map(|q| f32::from(i16::from_le_bytes(q)) / Q * c)
                    })
                    .collect::<Result<Vec<f32>, String>>()?
                    .into_boxed_slice(),
                t => return Err(format!("unknown brick tag {t}")),
            };
            vol.bricks.insert(key, data);
        }
        if r.at != b.len() {
            return Err("trailing bytes after sculpt volume".to_owned());
        }
        Ok(vol)
    }
}
