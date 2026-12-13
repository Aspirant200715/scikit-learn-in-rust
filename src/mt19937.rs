//! MT19937 draws compatible with NumPy's seeded RandomState.
mod sampling;
const SIZE: usize = 624;

#[derive(Clone)]
pub(crate) struct Mt19937 {
    state: [u32; SIZE],
    pos: usize,
    spare: Option<f64>,
}

impl Mt19937 {
    pub fn new(seed: u32) -> Self {
        let mut state = [0; SIZE];
        state[0] = seed;
        for i in 1..SIZE {
            let x = state[i - 1];
            state[i] = (x ^ (x >> 30))
                .wrapping_mul(1812433253)
                .wrapping_add(i as u32);
        }
        Self {
            state,
            pos: SIZE,
            spare: None,
        }
    }
    fn next(&mut self) -> u32 {
        if self.pos == SIZE {
            for i in 0..SIZE {
                let bits = (self.state[i] & 0x80000000) | (self.state[(i + 1) % SIZE] & 0x7fffffff);
                self.state[i] = self.state[(i + 397) % SIZE]
                    ^ (bits >> 1)
                    ^ if bits & 1 == 0 { 0 } else { 0x9908b0df };
            }
            self.pos = 0;
        }
        let mut x = self.state[self.pos];
        self.pos += 1;
        x ^= x >> 11;
        x ^= (x << 7) & 0x9d2c5680;
        x ^= (x << 15) & 0xefc60000;
        x ^ (x >> 18)
    }
    pub fn uniform(&mut self) -> f64 {
        let high = (self.next() >> 5) as u64;
        let low = (self.next() >> 6) as u64;
        ((high << 26) | low) as f64 / (1_u64 << 53) as f64
    }
    pub fn normal(&mut self) -> f64 {
        if let Some(v) = self.spare.take() {
            return v;
        }
        loop {
            let a = 2. * self.uniform() - 1.;
            let b = 2. * self.uniform() - 1.;
            let r = a * a + b * b;
            if r > 0. && r < 1. {
                let scale = (-2. * r.ln() / r).sqrt();
                self.spare = Some(a * scale);
                return b * scale;
            }
        }
    }
    /// Uniform index in 0..=max. Reject the excess instead of using modulo.
    pub fn interval(&mut self, max: usize) -> usize {
        if max == 0 {
            return 0;
        }
        let mask = usize::MAX >> max.leading_zeros();
        loop {
            let mut bits = self.next() as usize;
            if max > u32::MAX as usize {
                bits = bits.wrapping_shl(32) | self.next() as usize;
            }
            let v = bits & mask;
            if v <= max {
                return v;
            }
        }
    }
    pub fn permutation(&mut self, n: usize) -> Vec<usize> {
        let mut ids: Vec<_> = (0..n).collect();
        self.shuffle(&mut ids);
        ids
    }
    pub fn shuffle<T>(&mut self, ids: &mut [T]) {
        for i in (1..ids.len()).rev() {
            let j = self.interval(i);
            ids.swap(i, j);
        }
    }
}

// Preserve the position within a twist (and the spare Gaussian draw) so
// resuming training consumes the same sequence, without replaying old draws.
#[cfg(feature = "serde")]
impl serde::Serialize for Mt19937 {
    fn serialize<S: serde::Serializer>(&self, s: S) -> Result<S::Ok, S::Error> {
        (&self.state[..], self.pos, self.spare).serialize(s)
    }
}

#[cfg(feature = "serde")]
impl<'de> serde::Deserialize<'de> for Mt19937 {
    fn deserialize<D: serde::Deserializer<'de>>(d: D) -> Result<Self, D::Error> {
        let (words, pos, spare) = <(Vec<u32>, usize, Option<f64>)>::deserialize(d)?;
        if words.len() != SIZE
            || words.iter().all(|&v| v == 0)
            || pos > SIZE
            || spare.is_some_and(|v| !v.is_finite())
        {
            return Err(serde::de::Error::custom("invalid MT19937 state"));
        }
        let mut state = [0; SIZE];
        state.copy_from_slice(&words);
        Ok(Self { state, pos, spare })
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn numpy_permutation_fixture() {
        assert_eq!(
            Mt19937::new(747).permutation(18),
            [4, 1, 6, 7, 10, 3, 14, 9, 11, 16, 17, 8, 12, 15, 2, 0, 13, 5]
        );
    }
}
