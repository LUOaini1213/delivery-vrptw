//! The search against a hand example and against writing down every allowed route.

use crate::network::{
    bit, count_up_to, Arc, Customers, Direction, Network, Reach, Roads, Way, MAX_CUSTOMERS, TIME_TOL,
};
use crate::sweep::{sweep, through_roads, Answer, Question, Steps, Stopped, Workspace, RC_EPS};

/// An instance as plain tables; node 0 is the depot. Service takes no extra time.
#[derive(Clone)]
struct Town {
    dist: Vec<Vec<f64>>,
    ready: Vec<f64>,
    due: Vec<f64>,
    demand: Vec<u32>,
    capacity: u32,
}

impl Town {
    fn nodes(&self) -> usize {
        self.dist.len()
    }

    fn arcs(&self) -> Vec<(usize, usize)> {
        let n = self.nodes();
        (0..n * n)
            .map(|k| (k / n, k % n))
            .filter(|&(i, j)| i != j && self.ready[i] + self.dist[i][j] <= self.due[j] + TIME_TOL)
            .filter(|&(i, j)| self.demand[i] + self.demand[j] <= self.capacity)
            .collect()
    }

    fn direction(&self, ready: Vec<f64>, due: Vec<f64>, mut arcs: Vec<(usize, usize)>) -> Direction {
        let n = self.nodes();
        arcs.sort_unstable();
        // shortest times between customers, then who can still be reached when
        let mut time = vec![vec![f64::INFINITY; n]; n];
        for &(i, j) in arcs.iter().filter(|&&(i, j)| i > 0 && j > 0) {
            time[i][j] = self.dist[i][j];
        }
        for k in 1..n {
            for i in 1..n {
                for j in 1..n {
                    time[i][j] = time[i][j].min(time[i][k] + time[k][j]);
                }
            }
        }
        let reach = (0..n)
            .map(|i| {
                let mut pairs: Vec<(f64, Customers)> = (1..n)
                    .filter(|&k| i > 0 && k != i && time[i][k].is_finite())
                    .map(|k| (time[i][k] - due[k], bit(k)))
                    .collect();
                pairs.sort_by(|a, b| a.partial_cmp(b).unwrap());
                let mut masks = vec![0];
                for (_, b) in &pairs {
                    masks.push(masks.last().unwrap() | b);
                }
                Reach { slack: pairs.iter().map(|p| p.0).collect(), masks }
            })
            .collect();
        let arcs = arcs.iter().map(|&(i, j)| Arc { from: i, to: j, duration: self.dist[i][j], cost: self.dist[i][j] });
        Direction { ready, due, arcs: arcs.collect(), reach }
    }

    fn network(&self) -> Network {
        let h = self.due[0];
        let arcs = self.arcs();
        let mirrored = |v: &[f64]| v.iter().map(|t| h - t).collect::<Vec<_>>();
        let inner = arcs.iter().filter(|&&(i, j)| i > 0 && j > 0).map(|&(i, j)| self.dist[i][j]);
        let net = Network {
            customers: self.nodes() - 1,
            horizon: h,
            slice: inner.fold(h, f64::min),
            level: self.demand.clone(),
            max_level: self.capacity,
            forward: self.direction(self.ready.clone(), self.due.clone(), arcs.clone()),
            backward: self.direction(
                mirrored(&self.due),
                mirrored(&self.ready),
                arcs.iter().map(|&(i, j)| (j, i)).collect(),
            ),
        };
        net.check().unwrap();
        net
    }

    /// Every route allowed when customer i remembers only `memory[i - 1]`, written down one by one.
    fn walks(&self, roads: &Roads, memory: &[Customers]) -> Vec<(f64, Vec<usize>)> {
        let mut done = Vec::new();
        let mut open = vec![(vec![0usize], self.ready[0], 0u32, 0 as Customers, 0.0)];
        while let Some((route, t, load, seen, cost)) = open.pop() {
            let i = *route.last().unwrap();
            for j in (0..self.nodes()).filter(|&j| j != i) {
                let (arrival, load) = ((t + self.dist[i][j]).max(self.ready[j]), load + self.demand[j]);
                let arc = Arc { from: i, to: j, duration: self.dist[i][j], cost: self.dist[i][j] };
                let Some(step) = roads.cost(&arc, Way::Forward) else { continue };
                if arrival > self.due[j] + TIME_TOL || load > self.capacity || (j > 0 && seen & bit(j) != 0) {
                    continue;
                }
                let mut longer = route.clone();
                longer.push(j);
                if j == 0 {
                    done.push((cost + step, longer));
                } else {
                    open.push((longer, arrival, load, seen & memory[j - 1] | bit(j), cost + step));
                }
            }
        }
        done
    }
}

fn everyone(n: usize) -> Vec<Customers> {
    vec![(1 << n) - 1; n]
}

fn reduced(length: f64, route: &[usize], prices: &[f64], sigma: f64) -> f64 {
    length - route.iter().filter(|&&j| j > 0).map(|&j| prices[j - 1]).sum::<f64>() - sigma
}

fn one_sweep(net: &Network, work: &mut Workspace, question: Question) -> Answer {
    sweep(net, work, &question, &mut || false).unwrap()
}

/// The three sweeps of one exact call, as in `Pricer.exact`.
fn exact(
    net: &Network,
    work: &mut Workspace,
    prices: &[f64],
    sigma: f64,
    roads: &Roads,
    memory: &[Customers],
) -> Answer {
    let alone: Vec<_> = (1..=net.customers).map(bit).collect();
    let mut ask = |way, start_cost, memory: &[Customers], use_load, bounds: Option<&[Steps]>| {
        let question = Question { way, prices, start_cost, roads, memory, use_load, remember_all: false, bounds };
        one_sweep(net, work, question)
    };
    let ahead = ask(Way::Forward, -sigma, &alone, false, None);
    let back = ask(Way::Backward, 0.0, &alone, false, Some(&ahead.steps));
    ask(Way::Forward, -sigma, memory, true, Some(&back.steps))
}

/// Four customers A, B, C, D (1 to 4). B must be reached by time 6 and D by time 10; three parcels fit.
fn four_customers() -> Town {
    let dist = [[0, 3, 5, 4, 8], [3, 0, 4, 5, 5], [5, 4, 0, 3, 3], [4, 5, 3, 0, 6], [8, 5, 3, 6, 0]];
    Town {
        dist: dist.iter().map(|row| row.iter().map(|&d| d as f64).collect()).collect(),
        ready: vec![0.0; 5],
        due: vec![30.0, 30.0, 6.0, 30.0, 10.0],
        demand: vec![0, 1, 1, 1, 1],
        capacity: 3,
    }
}

const FOUR_PRICES: [f64; 4] = [6.0, 7.0, 5.0, 12.0];

#[test]
fn hand_example_with_four_customers() {
    // depot -> B (5) -> D (8) -> A (13) -> depot (16): length 16, prices 7 + 12 + 6 = 25, reduced cost -9
    let net = four_customers().network();
    let roads = Roads::new(5, &[], None).unwrap();
    let answer = exact(&net, &mut Workspace::default(), &FOUR_PRICES, 0.0, &roads, &everyone(4));
    let (routes, least) = answer.collect(10);
    assert_eq!(least, -9.0);
    assert_eq!(routes[0], (-9.0, vec![0, 2, 4, 1, 0]));
}

#[test]
fn hand_example_a_label_is_thrown_away() {
    // At C, "depot, B, C" (time 8, cost -4, 2 parcels) beats "depot, B, A, C" (time 14, cost -4, 3 parcels):
    // earlier, lighter, not dearer. So the longer one is thrown away, although it is allowed. Close the road
    // B -> C and it stays. (D -> C is closed in both cases; "depot, B, D, C" would beat both. The credit of 1
    // on C -> depot makes the longer route attractive at all: 18 - 1 - 18 = -1.)
    let net = four_customers().network();
    let mut credit = vec![0.0; 25];
    credit[3 * 5] = 1.0;
    let search = |closed: &[(usize, usize)]| {
        let roads = Roads::new(5, closed, Some(credit.clone())).unwrap();
        exact(&net, &mut Workspace::default(), &FOUR_PRICES, 0.0, &roads, &everyone(4)).collect(1000).0
    };
    let longer = (-1.0, vec![0, 2, 1, 3, 0]);
    assert!(!search(&[(4, 3)]).contains(&longer));
    assert!(search(&[(4, 3), (2, 3)]).contains(&longer));
}

/// Small deterministic number generator (xorshift), enough to make test cases.
struct Dice(u64);

impl Dice {
    fn below(&mut self, n: u64) -> u64 {
        self.0 ^= self.0 << 13;
        self.0 ^= self.0 >> 7;
        self.0 ^= self.0 << 17;
        (self.0 >> 11) % n
    }

    fn town(&mut self, customers: usize) -> Town {
        let nodes = customers + 1;
        let places: Vec<_> = (0..nodes).map(|_| (self.below(21) as f64, self.below(21) as f64)).collect();
        let dist = (0..nodes)
            .map(|i| {
                (0..nodes)
                    .map(|j| {
                        let (dx, dy) = (places[i].0 - places[j].0, places[i].1 - places[j].1);
                        (dx.hypot(dy) * 10.0).floor() / 10.0 + if i > 0 && j > 0 { 2.0 } else { 0.0 }
                    })
                    .collect()
            })
            .collect();
        let ready: Vec<_> = (0..nodes).map(|i| if i == 0 { 0.0 } else { self.below(60) as f64 }).collect();
        let due =
            (0..nodes).map(|i| if i == 0 { 150.0 } else { ready[i] + 10.0 + self.below(500) as f64 / 10.0 }).collect();
        let demand = (0..nodes).map(|i| if i == 0 { 0 } else { 1 + self.below(4) as u32 }).collect();
        Town { dist, ready, due, demand, capacity: 6 + self.below(5) as u32 }
    }

    fn prices(&mut self, town: &Town) -> (Vec<f64>, f64) {
        let prices = town.dist[0][1..].iter().map(|d| d * (0.4 + self.below(240) as f64 / 100.0)).collect();
        (prices, self.below(100) as f64 / 10.0 - 8.0)
    }

    fn roads(&mut self, nodes: usize) -> Roads {
        let closed: Vec<_> =
            (0..nodes * nodes).filter(|_| self.below(8) == 0).map(|k| (k / nodes, k % nodes)).collect();
        let credit = (self.below(2) == 0).then(|| {
            (0..nodes * nodes)
                .map(|_| if self.below(3) == 0 { self.below(180) as f64 / 10.0 - 6.0 } else { 0.0 })
                .collect()
        });
        Roads::new(nodes, &closed, credit).unwrap()
    }
}

#[test]
fn smallest_reduced_cost_equals_writing_down_all_routes() {
    let mut attractive = 0;
    let mut work = Workspace::default(); // shared on purpose: no case may see traces of the one before
    for case in 0..300 {
        let mut dice = Dice(977 + 7919 * case);
        let customers = 4 + (case % 2) as usize;
        let town = dice.town(customers);
        let (prices, sigma) = dice.prices(&town);
        let roads = dice.roads(customers + 1);
        // everybody remembers everybody, or only itself and one other customer
        let memory = match case % 3 {
            0 => (1..=customers).map(|j| bit(j) | bit(1 + dice.below(customers as u64) as usize)).collect(),
            _ => everyone(customers),
        };
        let all = town.walks(&roads, &memory);
        let costs: Vec<_> = all.iter().map(|(length, r)| reduced(*length, r, &prices, sigma)).collect();
        let best = costs.iter().copied().fold(0.0, f64::min);
        let (routes, least) = exact(&town.network(), &mut work, &prices, sigma, &roads, &memory).collect(60);
        assert!((least - if best < -RC_EPS { best } else { 0.0 }).abs() < 1e-7, "case {case}: {least} against {best}");
        attractive += usize::from(!routes.is_empty());
        for (cost, route) in routes {
            let at = all
                .iter()
                .position(|(_, r)| *r == route)
                .unwrap_or_else(|| panic!("case {case}: {route:?} is not allowed"));
            assert!((cost - costs[at]).abs() < 1e-9, "case {case}: {route:?}");
        }
    }
    assert!(attractive > 150, "only {attractive} cases had an attractive route");
}

#[test]
fn road_bounds_never_exceed_the_cheapest_route_through_the_road() {
    let mut exactly = 0;
    let mut work = Workspace::default();
    for case in 0..60 {
        let mut dice = Dice(31 + 6007 * case);
        let town = dice.town(4);
        let (prices, sigma) = dice.prices(&town);
        let (roads, memory, net) = (dice.roads(5), everyone(4), town.network());
        let mut both = [(Way::Forward, -sigma), (Way::Backward, 0.0)].into_iter().map(|(way, start_cost)| {
            let question = Question {
                way,
                prices: &prices,
                start_cost,
                roads: &roads,
                memory: &memory,
                use_load: false,
                remember_all: false,
                bounds: None,
            };
            one_sweep(&net, &mut work, question).steps
        });
        let (ahead, back) = (both.next().unwrap(), both.next().unwrap());
        let bounds = through_roads(&net, &roads, sigma, &ahead, &back);
        for (length, route) in town.walks(&roads, &memory) {
            for (a, b) in route.iter().zip(&route[1..]) {
                let bound = bounds.iter().find(|x| (x.0, x.1) == (*a, *b)).expect("a used road has a bound").2;
                let cost = reduced(length, &route, &prices, sigma);
                assert!(bound <= cost + 1e-9, "case {case}: road {a} -> {b}, {bound} above {cost}");
                exactly += usize::from((bound - cost).abs() < 1e-9);
            }
        }
    }
    assert!(exactly > 200, "the bounds say almost nothing: {exactly}");
}

#[test]
fn the_quick_variant_only_returns_real_routes() {
    let mut found = 0;
    for case in 0..100 {
        let mut dice = Dice(5 + 104_729 * case);
        let town = dice.town(5);
        let (prices, sigma) = dice.prices(&town);
        let roads = dice.roads(6);
        let alone: Vec<_> = (1..=5).map(bit).collect();
        let question = Question {
            way: Way::Forward,
            prices: &prices,
            start_cost: -sigma,
            roads: &roads,
            memory: &alone,
            use_load: true,
            remember_all: true,
            bounds: None,
        };
        let answer = one_sweep(&town.network(), &mut Workspace::default(), question);
        let all = town.walks(&roads, &everyone(5));
        for (cost, route) in answer.collect(60).0 {
            let (length, _) = all.iter().find(|(_, r)| *r == route).expect("feasible and without repeats");
            assert!((cost - reduced(*length, &route, &prices, sigma)).abs() < 1e-9 && cost < -RC_EPS);
            found += 1;
        }
    }
    assert!(found > 100);
}

#[test]
fn a_sweep_that_ran_out_of_time_leaves_no_traces() {
    let net = four_customers().network();
    let roads = Roads::new(5, &[], None).unwrap();
    let memory = everyone(4);
    let question = || Question {
        way: Way::Forward,
        prices: &FOUR_PRICES,
        start_cost: 0.0,
        roads: &roads,
        memory: &memory,
        use_load: true,
        remember_all: false,
        bounds: None,
    };
    let fresh = one_sweep(&net, &mut Workspace::default(), question());
    let mut work = Workspace::default();
    let mut slices = 0;
    let stopped = sweep(&net, &mut work, &question(), &mut || {
        slices += 1;
        slices > 2
    });
    assert_eq!((stopped.unwrap_err(), slices), (Stopped::OutOfTime, 3));
    let again = one_sweep(&net, &mut work, question());
    assert_eq!((again.found, again.steps, again.kept), (fresh.found, fresh.steps, fresh.kept));
}

#[test]
fn a_window_that_closes_on_arrival_is_met_and_one_that_closed_before_is_not() {
    for (due, served) in [(5.0, true), (4.9, false)] {
        let mut town = four_customers();
        town.due[2] = due;
        let roads = Roads::new(5, &[], None).unwrap();
        let routes =
            exact(&town.network(), &mut Workspace::default(), &FOUR_PRICES, 0.0, &roads, &everyone(4)).collect(99).0;
        assert_eq!(routes.iter().any(|(_, r)| r.contains(&2)), served);
    }
    // the depot closes too: B, D, A is back at 16. The quick variant has no bounds from the other direction, so
    // there the check at the end of the route stands alone.
    for (closing, home) in [(16.0, true), (15.9, false)] {
        let mut town = four_customers();
        town.due[0] = closing;
        let (net, roads, memory) = (town.network(), Roads::new(5, &[], None).unwrap(), everyone(4));
        let slow = exact(&net, &mut Workspace::default(), &FOUR_PRICES, 0.0, &roads, &memory);
        let question = Question {
            way: Way::Forward,
            prices: &FOUR_PRICES,
            start_cost: 0.0,
            roads: &roads,
            memory: &memory,
            use_load: true,
            remember_all: true,
            bounds: None,
        };
        let quick = one_sweep(&net, &mut Workspace::default(), question);
        for answer in [slow, quick] {
            assert_eq!(answer.collect(99).0.iter().any(|(_, r)| *r == [0, 2, 4, 1, 0]), home);
        }
    }
}

#[test]
fn only_a_few_routes_per_last_customer_are_returned() {
    let town = Town {
        dist: (0..7).map(|i| (0..7).map(|j| if i == j { 0.0 } else { 1.0 }).collect()).collect(),
        ready: vec![0.0; 7],
        due: vec![50.0; 7],
        demand: vec![0, 1, 1, 1, 1, 1, 1],
        capacity: 3,
    };
    let roads = Roads::new(7, &[], None).unwrap();
    let answer = exact(&town.network(), &mut Workspace::default(), &[3.0; 6], 0.0, &roads, &everyone(6));
    let (routes, least) = answer.collect(16);
    assert_eq!(least, -5.0); // three customers: length 4, prices 9
    assert_eq!(routes.len(), 16);
    assert!(routes.windows(2).all(|w| w[0].0 <= w[1].0));
    for last in 1..7 {
        assert!(routes.iter().filter(|(_, r)| r[r.len() - 2] == last).count() <= 3);
    }
    assert_eq!(answer.collect(2).0.len(), 2);
}

#[test]
fn step_functions_and_reach_lists_include_their_edges() {
    assert_eq!([0.9, 1.0, 1.5, 3.0].map(|x| count_up_to(&[1.0, 2.0, 3.0], x)), [0, 1, 1, 3]);
    let steps = Steps { times: vec![2.0, 5.0], costs: vec![-1.0, -4.0] };
    assert_eq!([1.9, 2.0, 4.9, 5.0, 99.0].map(|t| steps.at(t)), [f64::INFINITY, -1.0, -1.0, -4.0, -4.0]);
    let reach = Reach { slack: vec![-9.0, -4.0], masks: vec![0, 1, 3] };
    assert_eq!([4.0, 4.1, 9.0, 9.1].map(|t| reach.at(t)), [3, 1, 1, 0]);
}

#[test]
fn a_network_that_does_not_fit_together_is_refused() {
    let good = four_customers().network();
    let breakages: [fn(&mut Network); 8] = [
        |n| n.customers = 0,
        |n| n.customers = 129,
        |n| n.level.truncate(2),
        |n| n.slice = 0.0,
        |n| n.max_level = u32::MAX,
        |n| n.level[1] = n.max_level + 1,
        |n| n.forward.arcs[0].to = 9,
        |n| n.backward.reach[1].masks.clear(),
    ];
    for (k, spoil) in breakages.iter().enumerate() {
        let mut net = good.clone();
        spoil(&mut net);
        assert!(net.check().is_err(), "breakage {k}");
    }
    assert!(Roads::new(3, &[(0, 3)], None).is_err());
    assert!(Roads::new(3, &[], Some(vec![0.0; 8])).is_err());
}

#[test]
fn every_customer_has_a_bit_of_its_own() {
    let all = (1..=MAX_CUSTOMERS).map(bit).fold(0, |seen, b| {
        assert_eq!((seen & b, b.count_ones()), (0, 1));
        seen | b
    });
    assert_eq!(all, Customers::MAX);
}

#[test]
fn a_question_with_too_large_tables_is_refused_and_asks_for_no_memory() {
    let mut net = four_customers().network();
    let roads = Roads::new(5, &[], None).unwrap();
    let ask = |net: &Network, memory: &[Customers]| {
        let question = Question {
            way: Way::Forward,
            prices: &FOUR_PRICES,
            start_cost: 0.0,
            roads: &roads,
            memory,
            use_load: true,
            remember_all: false,
            bounds: None,
        };
        let mut work = Workspace::default();
        let answer = sweep(net, &mut work, &question, &mut || false);
        (answer, work.table_cells())
    };
    // 16 others remembered by one customer (12 of them do not even exist here)
    let mut memory = everyone(4);
    memory[2] = (1 << 17) - 1;
    let (answer, cells) = ask(&net, &memory);
    assert_eq!(
        (answer.unwrap_err(), cells),
        (Stopped::TooLarge("a customer can remember at most 15 others, not 16".into()), 0)
    );
    // tables of 16 or 32 rows and 2^20 columns: more than 2^26 numbers together
    net.max_level = (1 << 20) - 1;
    let memory: Vec<Customers> = (1..=4).map(|j| 0b111110 | bit(j)).collect();
    let (answer, cells) = ask(&net, &memory);
    assert!(matches!(answer, Err(Stopped::TooLarge(why)) if why.starts_with("the search tables would need")));
    assert_eq!(cells, 0);
}
