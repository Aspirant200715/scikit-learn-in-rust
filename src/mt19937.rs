//! Seeded MT19937 and rejection sampling for NumPy RandomState permutations.
const SIZE: usize = 624;

pub(crate) struct Mt19937 {
    state: [u32; SIZE],
    pos: usize,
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
        Self { state, pos: SIZE }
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
    pub fn permutation(&mut self, n: usize) -> Vec<usize> {
        let mut ids: Vec<_> = (0..n).collect();
        for i in (1..n).rev() {
            let mask = usize::MAX >> i.leading_zeros();
            let j = loop {
                let mut bits = self.next() as usize;
                if i > u32::MAX as usize {
                    bits = bits.wrapping_shl(32) | self.next() as usize;
                }
                let v = bits & mask;
                if v <= i {
                    break v;
                }
            };
            ids.swap(i, j);
        }
        ids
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
