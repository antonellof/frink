//! Which activations of a batch are alive.
//!
//! The walk keeps an activation for as long as a later depth mix or loop
//! pass reads it, and drops it after. A [`Row`] is its place in the run's
//! pool, given back when the last clone is dropped, so a batch holds the
//! residual blocks and the bank rather than every layer's output. The
//! encoder is serial: a place given out again is written after everything
//! that read it before.

use std::cell::RefCell;
use std::rc::Rc;

/// An activation of the batch: `[rows, n_embd]` floats of the pool.
#[derive(Clone, Debug)]
pub struct Row(Rc<Lease>);

#[derive(Debug)]
struct Lease {
    at: u32,
    pool: Rc<RefCell<Places>>,
}

impl Drop for Lease {
    fn drop(&mut self) {
        self.pool.borrow_mut().free.push(self.at);
    }
}

impl Row {
    pub(crate) fn at(&self) -> usize {
        self.0.at as usize
    }
}

#[derive(Debug, Default)]
struct Places {
    free: Vec<u32>,
    /// Places ever given out: the pool's size in activations.
    made: u32,
}

/// Gives out the places. [`Self::peak`] after a walk is the size of the
/// pool that walk needs, which the engine asks for by walking once without
/// a device.
#[derive(Debug, Default, Clone)]
pub struct RowPool(Rc<RefCell<Places>>);

impl RowPool {
    pub fn take(&self) -> Row {
        let mut places = self.0.borrow_mut();
        let at = places.free.pop().unwrap_or_else(|| {
            places.made += 1;
            places.made - 1
        });
        drop(places);
        Row(Rc::new(Lease {
            at,
            pool: Rc::clone(&self.0),
        }))
    }

    /// The input of a layer's FFN and the layer's output, in the order
    /// [`super::InklingRun::layer`] takes them, so a walk without a device
    /// takes as many places as one with it.
    pub fn take_layer(&self) -> [Row; 2] {
        [self.take(), self.take()]
    }

    pub fn peak(&self) -> usize {
        self.0.borrow().made as usize
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Sabotage: do not push the place back in `Lease::drop`; red.
    #[test]
    fn a_place_is_given_again_only_when_its_last_holder_is_gone() {
        let pool = RowPool::default();
        let (a, b) = (pool.take(), pool.take());
        let kept = a.clone();
        drop(a);
        assert_eq!(pool.take().at(), 2, "a clone still holds the first");
        drop(kept);
        let again = pool.take();
        assert!(again.at() != b.at() && again.at() < 3);
        assert_eq!(pool.peak(), 3);
    }
}
