//! Rows and columns: a small box layout solved on the CPU, for code that builds screens.
//!
//! The engine's UI components place each element by an anchor and an offset in its container,
//! which is exact but leaves the arithmetic to whoever builds the screen. A [`Flow`] tree states
//! structure instead ("a row of an icon, a name that takes the room left over, and a count"), and
//! [`solve`] turns it into rectangles: each node's place inside its parent, in the caller's units.
//! Spawn one UI element per node at that rectangle (`UiAnchor::TopLeft`, the rectangle's offset
//! and size) and the screen is laid out.
//!
//! The model is the common one (Godot's containers, CSS flexbox without wrapping):
//!
//! - a node lays its children out in a [`Dir::Row`], a [`Dir::Column`], or all on top of each
//!   other ([`Dir::Stack`]), inside its padding, `gap` apart;
//! - along that direction a child takes its minimum size, and children with `grow` share what is
//!   left in proportion; across it a child fills the parent unless `align` says otherwise;
//! - a leaf's minimum size is its `min`; a leaf whose height depends on its width (wrapped text)
//!   gives `height_for_width`.
//!
//! Nothing here reads the world or a font: a text leaf is measured by the caller (see
//! [`crate::text_block`]) and handed in as numbers, so the solver is exact, fast and easy to test.

/// How a node lays out its children.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum Dir {
    /// Left to right.
    Row,
    /// Top to bottom.
    #[default]
    Column,
    /// Every child takes the whole content box (a card's wash under its words, an overlay).
    Stack,
}

/// Where a child sits across its parent's direction (or on both axes in a [`Dir::Stack`]) when
/// it doesn't fill it.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub enum Align {
    /// Stretch to the parent's content box.
    #[default]
    Fill,
    Start,
    Center,
    End,
}

/// Wrapped text's height at a width, both in the caller's units.
pub type HeightForWidth = Box<dyn Fn(f32) -> f32>;

/// One box in the tree.
#[derive(Default)]
pub struct Flow {
    pub dir: Dir,
    /// The smallest it can be (for a leaf, its content: an icon's size, one line of text). A
    /// container is never smaller than its children need, whatever this says.
    pub min: [f32; 2],
    /// The largest it may be on each axis (0 = no limit). A wide page column stops growing here.
    pub max: [f32; 2],
    /// Its share of the room left over along the parent's direction (0 = none: it keeps its
    /// minimum).
    pub grow: f32,
    /// Across the parent's direction.
    pub align: Align,
    /// Along the parent's direction, where the children sit as a group when none of them grows.
    pub justify: Align,
    /// Left, top, right, bottom, inside the box.
    pub padding: [f32; 4],
    /// Between children.
    pub gap: f32,
    /// Growing children split the room by their shares alone, not on top of their minimums:
    /// two cards with `grow: 1` come out the same width whatever they hold (a child still never
    /// goes below its minimum).
    pub even: bool,
    /// For a leaf whose height follows its width (wrapped text). `min[0]` is then the narrowest
    /// it should go, and `min[1]` is ignored once a width is known.
    pub height_for_width: Option<HeightForWidth>,
    pub children: Vec<Flow>,
}

/// A solved node: its rectangle `[x, y, w, h]` relative to its parent's top-left, and its
/// children in the same order as the tree's.
#[derive(Clone, Debug, PartialEq)]
pub struct Placed {
    pub rect: [f32; 4],
    pub children: Vec<Placed>,
}

impl Flow {
    /// A row with `gap` between its children.
    pub fn row(gap: f32) -> Flow {
        Flow { dir: Dir::Row, gap, ..Default::default() }
    }

    /// A column with `gap` between its children.
    pub fn column(gap: f32) -> Flow {
        Flow { dir: Dir::Column, gap, ..Default::default() }
    }

    /// Children on top of each other.
    pub fn stack() -> Flow {
        Flow { dir: Dir::Stack, ..Default::default() }
    }

    /// A leaf of a fixed size.
    pub fn leaf(w: f32, h: f32) -> Flow {
        Flow { min: [w, h], ..Default::default() }
    }

    /// Empty room that takes whatever is left over.
    pub fn spacer() -> Flow {
        Flow { grow: 1.0, ..Default::default() }
    }

    pub fn with(mut self, child: Flow) -> Flow {
        self.children.push(child);
        self
    }

    /// The smallest size the node needs: its own minimum, or its children's with gaps and padding.
    pub fn min_size(&self) -> [f32; 2] {
        let pad = [self.padding[0] + self.padding[2], self.padding[1] + self.padding[3]];
        let mut need = [0.0f32; 2];
        let gaps = self.gap * self.children.len().saturating_sub(1) as f32;
        for c in &self.children {
            let m = c.min_size();
            match self.dir {
                Dir::Row => {
                    need[0] += m[0];
                    need[1] = need[1].max(m[1]);
                }
                Dir::Column => {
                    need[0] = need[0].max(m[0]);
                    need[1] += m[1];
                }
                Dir::Stack => {
                    need[0] = need[0].max(m[0]);
                    need[1] = need[1].max(m[1]);
                }
            }
        }
        match self.dir {
            Dir::Row => need[0] += gaps,
            Dir::Column => need[1] += gaps,
            Dir::Stack => {}
        }
        let mut out = [(need[0] + pad[0]).max(self.min[0]), (need[1] + pad[1]).max(self.min[1])];
        for k in 0..2 {
            if self.max[k] > 0.0 {
                out[k] = out[k].min(self.max[k].max(need[k] + pad[k]));
            }
        }
        out
    }

    /// The height the node needs once its width is known: wrapped text reflows, and so does
    /// everything that holds it.
    pub fn height_at(&self, width: f32) -> f32 {
        if let Some(f) = &self.height_for_width {
            return f(width).max(0.0);
        }
        if self.children.is_empty() {
            return self.min[1];
        }
        let inner_w = (width - self.padding[0] - self.padding[2]).max(0.0);
        let pad_h = self.padding[1] + self.padding[3];
        let h = match self.dir {
            Dir::Column => {
                let gaps = self.gap * self.children.len().saturating_sub(1) as f32;
                self.children.iter().map(|c| c.height_at(c.width_in(inner_w))).sum::<f32>() + gaps
            }
            Dir::Stack => self.children.iter().map(|c| c.height_at(c.width_in(inner_w))).fold(0.0, f32::max),
            Dir::Row => {
                let widths = self.main_sizes(inner_w, 0);
                self.children.iter().zip(&widths).map(|(c, w)| c.height_at(*w)).fold(0.0, f32::max)
            }
        };
        (h + pad_h).max(self.min[1])
    }

    /// The width a child takes across a column or in a stack `inner` wide.
    fn width_in(&self, inner: f32) -> f32 {
        let w = match self.align {
            Align::Fill => inner,
            _ => self.min_size()[0].min(inner),
        };
        if self.max[0] > 0.0 { w.min(self.max[0]) } else { w }
    }

    /// Each child's size along axis `k` (0 for a row, 1 for a column) in `inner` room: minimums,
    /// plus the room left over shared among the children that grow.
    fn main_sizes(&self, inner: f32, k: usize) -> Vec<f32> {
        let mut sizes: Vec<f32> = self.children.iter().map(|c| c.min_size()[k]).collect();
        let gaps = self.gap * self.children.len().saturating_sub(1) as f32;
        if self.even {
            // The room that isn't the fixed children's, dealt by share; a child whose minimum is
            // more than its share keeps its minimum and the others share what remains.
            let mut open: Vec<usize> = (0..self.children.len()).filter(|&i| self.children[i].grow > 0.0).collect();
            let fixed: f32 = (0..self.children.len()).filter(|i| !open.contains(i)).map(|i| sizes[i]).sum();
            let mut room = inner - gaps - fixed;
            loop {
                let total: f32 = open.iter().map(|&i| self.children[i].grow).sum();
                let over: Vec<usize> = open
                    .iter()
                    .copied()
                    .filter(|&i| sizes[i] > room * self.children[i].grow / total.max(1e-6))
                    .collect();
                if over.is_empty() || over.len() == open.len() {
                    if over.is_empty() {
                        for &i in &open {
                            sizes[i] = room * self.children[i].grow / total.max(1e-6);
                        }
                    }
                    break;
                }
                room -= over.iter().map(|&i| sizes[i]).sum::<f32>();
                open.retain(|i| !over.contains(i));
            }
            return sizes;
        }
        let mut left = inner - gaps - sizes.iter().sum::<f32>();
        // Growing children share the room left over; one that reaches its maximum hands its
        // share back, so the rest is dealt again.
        let mut open: Vec<usize> = (0..self.children.len()).filter(|&i| self.children[i].grow > 0.0).collect();
        while left > 0.01 && !open.is_empty() {
            let total: f32 = open.iter().map(|&i| self.children[i].grow).sum();
            let mut used = 0.0;
            let mut still = Vec::new();
            for &i in &open {
                let c = &self.children[i];
                let mut add = left * c.grow / total;
                if c.max[k] > 0.0 && sizes[i] + add >= c.max[k] {
                    add = (c.max[k] - sizes[i]).max(0.0);
                } else {
                    still.push(i);
                }
                sizes[i] += add;
                used += add;
            }
            left -= used;
            if still.len() == open.len() {
                break;
            }
            open = still;
        }
        sizes
    }
}

/// Lays the tree out in a box of `size`, which the root fills. Children that don't fit keep their
/// minimums and run past the edge (the caller scrolls or clips).
pub fn solve(root: &Flow, size: [f32; 2]) -> Placed {
    arrange(root, [0.0, 0.0, size[0], size[1]])
}

fn offset(align: Align, room: f32, size: f32) -> f32 {
    match align {
        Align::Fill | Align::Start => 0.0,
        Align::Center => (room - size) * 0.5,
        Align::End => room - size,
    }
}

fn arrange(node: &Flow, rect: [f32; 4]) -> Placed {
    let [_, _, w, h] = rect;
    let inner = [
        node.padding[0],
        node.padding[1],
        (w - node.padding[0] - node.padding[2]).max(0.0),
        (h - node.padding[1] - node.padding[3]).max(0.0),
    ];
    let mut children = Vec::with_capacity(node.children.len());
    match node.dir {
        Dir::Stack => {
            for c in &node.children {
                let cw = c.width_in(inner[2]);
                let ch = match c.align {
                    Align::Fill => inner[3],
                    _ => c.height_at(cw).min(inner[3]),
                };
                let x = inner[0] + offset(c.align, inner[2], cw);
                let y = inner[1] + offset(c.align, inner[3], ch);
                children.push(arrange(c, [x, y, cw, ch]));
            }
        }
        Dir::Row => {
            let widths = node.main_sizes(inner[2], 0);
            let gaps = node.gap * node.children.len().saturating_sub(1) as f32;
            let used: f32 = widths.iter().sum::<f32>() + gaps;
            let mut x = inner[0] + offset(node.justify, inner[2], used).max(0.0);
            for (c, &cw) in node.children.iter().zip(&widths) {
                let ch = match c.align {
                    Align::Fill => inner[3],
                    _ => c.height_at(cw).min(inner[3]),
                };
                let ch = if c.max[1] > 0.0 { ch.min(c.max[1]) } else { ch };
                let y = inner[1] + offset(c.align, inner[3], ch);
                children.push(arrange(c, [x, y, cw, ch]));
                x += cw + node.gap;
            }
        }
        Dir::Column => {
            // A column's children know their widths first, so wrapped text can say how tall it is.
            let widths: Vec<f32> = node.children.iter().map(|c| c.width_in(inner[2])).collect();
            let mut heights: Vec<f32> = node.children.iter().zip(&widths).map(|(c, &cw)| c.height_at(cw)).collect();
            let gaps = node.gap * node.children.len().saturating_sub(1) as f32;
            let mut left = inner[3] - gaps - heights.iter().sum::<f32>();
            let total: f32 = node.children.iter().map(|c| c.grow).sum();
            if left > 0.0 && total > 0.0 {
                for (c, hgt) in node.children.iter().zip(heights.iter_mut()) {
                    if c.grow > 0.0 {
                        let mut add = left * c.grow / total;
                        if c.max[1] > 0.0 {
                            add = add.min((c.max[1] - *hgt).max(0.0));
                        }
                        *hgt += add;
                    }
                }
                left = inner[3] - gaps - heights.iter().sum::<f32>();
            }
            // What's still left (nothing grew, or the growers hit their maximums) places the group.
            let used = inner[3] - left;
            let mut y = inner[1] + offset(node.justify, inner[3], used).max(0.0);
            for ((c, &cw), &ch) in node.children.iter().zip(&widths).zip(&heights) {
                let x = inner[0] + offset(c.align, inner[2], cw);
                children.push(arrange(c, [x, y, cw, ch]));
                y += ch + node.gap;
            }
        }
    }
    Placed { rect, children }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_row_shares_what_is_left_among_growing_children() {
        let row = Flow::row(10.0)
            .with(Flow::leaf(40.0, 40.0))
            .with(Flow { grow: 1.0, min: [20.0, 10.0], ..Default::default() })
            .with(Flow { grow: 3.0, ..Default::default() })
            .with(Flow::leaf(30.0, 20.0));
        let p = solve(&row, [400.0, 50.0]);
        let x: Vec<f32> = p.children.iter().map(|c| c.rect[0]).collect();
        let w: Vec<f32> = p.children.iter().map(|c| c.rect[2]).collect();
        // 400 - 30 gaps - 90 minimums = 280 left: 70 and 210.
        assert_eq!(w, vec![40.0, 90.0, 210.0, 30.0]);
        assert_eq!(x, vec![0.0, 50.0, 150.0, 370.0]);
        assert!(p.children.iter().all(|c| c.rect[3] == 50.0), "children fill across by default");
    }

    #[test]
    fn a_column_fits_its_children_and_padding() {
        let col = Flow { padding: [8.0, 6.0, 8.0, 6.0], ..Flow::column(4.0) }
            .with(Flow::leaf(100.0, 20.0))
            .with(Flow::leaf(60.0, 30.0));
        assert_eq!(col.min_size(), [116.0, 66.0]);
        let p = solve(&col, [200.0, 100.0]);
        assert_eq!(p.children[0].rect, [8.0, 6.0, 184.0, 20.0]);
        assert_eq!(p.children[1].rect, [8.0, 30.0, 184.0, 30.0]);
    }

    #[test]
    fn alignment_keeps_a_child_at_its_own_size() {
        let row = Flow::row(0.0)
            .with(Flow { align: Align::Center, ..Flow::leaf(20.0, 20.0) })
            .with(Flow { align: Align::End, ..Flow::leaf(20.0, 10.0) });
        let p = solve(&row, [100.0, 60.0]);
        assert_eq!(p.children[0].rect, [0.0, 20.0, 20.0, 20.0]);
        assert_eq!(p.children[1].rect, [20.0, 50.0, 20.0, 10.0]);
    }

    #[test]
    fn wrapped_text_makes_its_column_taller() {
        // 600 units of text at 20 a line: narrower means more lines.
        let text = || Flow {
            min: [50.0, 20.0],
            height_for_width: Some(Box::new(|w: f32| (600.0 / w.max(1.0)).ceil() * 20.0)),
            ..Default::default()
        };
        let col = Flow::column(0.0).with(text()).with(Flow::leaf(10.0, 10.0));
        assert_eq!(col.height_at(300.0), 50.0);
        assert_eq!(col.height_at(100.0), 130.0);
        let p = solve(&col, [100.0, 500.0]);
        assert_eq!(p.children[0].rect, [0.0, 0.0, 100.0, 120.0]);
        assert_eq!(p.children[1].rect[1], 120.0);
        // In a row the text's width is what's left after its neighbours.
        let row = Flow::row(0.0).with(Flow::leaf(100.0, 10.0)).with(Flow { grow: 1.0, ..text() });
        assert_eq!(row.height_at(400.0), 40.0);
    }

    #[test]
    fn a_maximum_stops_growth_and_hands_the_room_on() {
        let row = Flow::row(0.0)
            .with(Flow { grow: 1.0, max: [50.0, 0.0], ..Default::default() })
            .with(Flow { grow: 1.0, ..Default::default() });
        let p = solve(&row, [300.0, 10.0]);
        assert_eq!(p.children[0].rect[2], 50.0);
        assert_eq!(p.children[1].rect[2], 250.0);
    }

    #[test]
    fn an_even_row_gives_equal_shares_whatever_the_children_hold() {
        let row = Flow { even: true, ..Flow::row(10.0) }
            .with(Flow { grow: 1.0, min: [80.0, 0.0], ..Default::default() })
            .with(Flow { grow: 1.0, min: [20.0, 0.0], ..Default::default() })
            .with(Flow::leaf(30.0, 5.0));
        let p = solve(&row, [250.0, 5.0]);
        assert_eq!(p.children.iter().map(|c| c.rect[2]).collect::<Vec<_>>(), vec![100.0, 100.0, 30.0]);
        // A child that needs more than its share keeps it, and the other takes the rest.
        let p = solve(&row, [150.0, 5.0]);
        assert_eq!(p.children.iter().map(|c| c.rect[2]).collect::<Vec<_>>(), vec![80.0, 20.0, 30.0]);
    }

    #[test]
    fn a_stack_overlays_and_centres() {
        let s = Flow::stack().with(Flow::default()).with(Flow { align: Align::Center, ..Flow::leaf(20.0, 10.0) });
        let p = solve(&s, [100.0, 50.0]);
        assert_eq!(p.children[0].rect, [0.0, 0.0, 100.0, 50.0]);
        assert_eq!(p.children[1].rect, [40.0, 20.0, 20.0, 10.0]);
    }

    #[test]
    fn justify_centres_a_row_that_has_room() {
        let row =
            Flow { justify: Align::Center, ..Flow::row(10.0) }.with(Flow::leaf(20.0, 5.0)).with(Flow::leaf(30.0, 5.0));
        let p = solve(&row, [100.0, 5.0]);
        assert_eq!(p.children[0].rect[0], 20.0);
        assert_eq!(p.children[1].rect[0], 50.0);
    }
}
