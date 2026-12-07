//! Small scoped-thread helpers. Work is split into fixed contiguous pieces and results are
//! returned in input order, so the output never depends on thread timing.

use std::sync::Mutex;

fn threads() -> usize {
    std::thread::available_parallelism().map_or(4, |n| n.get())
}

/// Calls `f(slab_index, slab)` for every `plane`-sized slab of `data` on worker threads.
pub fn par_slabs(data: &mut [f32], plane: usize, f: impl Fn(usize, &mut [f32]) + Sync) {
    let slabs: Vec<(usize, &mut [f32])> = data.chunks_mut(plane.max(1)).enumerate().collect();
    let queue = Mutex::new(slabs.into_iter());
    std::thread::scope(|s| {
        for _ in 0..threads() {
            s.spawn(|| loop {
                let job = queue.lock().ok().and_then(|mut q| q.next());
                let Some((k, slab)) = job else { break };
                f(k, slab);
            });
        }
    });
}

/// `items.iter().map(f).collect()` on worker threads, in input order.
pub fn par_map<T: Sync, R: Send>(items: &[T], f: impl Fn(&T) -> R + Sync) -> Vec<R> {
    let n = threads();
    if items.len() < 4 || n <= 1 {
        return items.iter().map(&f).collect();
    }
    let piece = items.len().div_ceil(n);
    let f = &f;
    std::thread::scope(|s| {
        let jobs: Vec<_> = items
            .chunks(piece)
            .map(|c| (c, s.spawn(move || c.iter().map(f).collect::<Vec<R>>())))
            .collect();
        jobs.into_iter()
            .flat_map(|(c, h)| h.join().unwrap_or_else(|_| c.iter().map(f).collect()))
            .collect()
    })
}
