/- Exact conditional performance claims. Only the supplied numbers are in scope.
   No native evaluation, external solver, imports or proof placeholders. -/
namespace GpuLab

structure Ratio where
  num : Nat
  den : Nat

structure Policy where
  pairs : Nat
  drift : Ratio     -- maximum absolute baseline shift
  cells : List (Nat × Bool × Bool × Nat × Nat)  -- metric ID, targeted, higher is better, margin

structure Pair where
  baseline : Ratio
  candidate : Ratio
  baselineError : Ratio
  candidateError : Ratio

structure Marks where
  origin : Ratio     -- first accepted or complete, correct reference median
  best : Ratio       -- best historical paired ratio, including 1
  absolute : Ratio   -- best historical median, including the reference

structure Cell where
  id : Nat
  target : Bool
  higher : Bool
  margin : Ratio   -- required gain for a target or allowed loss for a protected cell
  prior : Option Marks
  tolerance : Ratio
  observations : List Pair

def within (a b : Ratio) : Bool :=
  decide (0 < a.den ∧ 0 < b.den ∧ a.num * b.den ≤ b.num * a.den)

/-- Positive denominators, then compare by cross multiplication. -/
def meets (c : Cell) (a r : Ratio) : Bool :=
  let d := c.margin
  let l := r.num * a.den * d.den
  let base := r.den * a.num
  let factor := if c.target == c.higher then d.den + d.num else d.den - d.num
  decide (d.num < d.den ∧ (c.target = true → 0 < d.num) ∧
          0 < r.num ∧ 0 < r.den ∧ 0 < a.den ∧ 0 < a.num) &&
    (if c.higher then decide (base * factor ≤ l) else decide (l ≤ base * factor))

def divide (a b : Ratio) : Ratio := ⟨a.num * b.den, a.den * b.num⟩

def multiply (a b : Ratio) : Ratio := ⟨a.num * b.num, a.den * b.den⟩

-- At most 50 observations. Structural recursion reduces directly in the kernel.
def insertRatio (v : Ratio) : List Ratio → List Ratio
  | [] => [v]
  | x :: xs => if within v x then v :: x :: xs else x :: insertRatio v xs

def medianEven (xs : List Ratio) : Ratio :=
  let sorted := xs.foldr insertRatio []
  let k := xs.length / 2
  match sorted[k - 1]?, sorted[k]? with
  | some a, some b => ⟨a.num * b.den + b.num * a.den, 2 * a.den * b.den⟩
  | _, _ => ⟨0, 0⟩

def drift (c : Cell) : Ratio :=
  match c.prior with
  | none => ⟨0, 1⟩
  | some prev =>
    let r := divide (medianEven (c.observations.map Pair.baseline)) prev.origin
    ⟨r.num - r.den + (r.den - r.num), r.den⟩

def monotone (c : Cell) : Bool :=
  match c.prior with
  | none => true
  | some prev =>
    decide (0 < prev.origin.num) &&
    (if c.higher then within ⟨1, 1⟩ prev.best && within prev.origin prev.absolute
     else within prev.best ⟨1, 1⟩ && within prev.absolute prev.origin)

def acceptable (c : Cell) (r : Pair) : Bool :=
  let relative := divide r.candidate r.baseline
  within r.baselineError c.tolerance && within r.candidateError c.tolerance &&
  meets c ⟨1, 1⟩ relative &&
  (match c.prior with
    | none => true
    | some prev => meets c prev.best relative && meets c prev.absolute r.candidate)

def safe (p : Policy) (c : Cell) : Bool :=
  decide (c.observations.length = p.pairs ∧ c.margin.num < c.margin.den ∧
    (c.target = true → 0 < c.margin.num)) &&
  monotone c && within (drift c) p.drift && c.observations.all (acceptable c)

def covers (p : Policy) (cs : List Cell) : Bool :=
  decide (cs.map (fun c => (c.id, c.target, c.higher, c.margin.num, c.margin.den)) = p.cells) &&
  decide (2 ≤ p.pairs ∧ p.pairs % 2 = 0 ∧ p.drift.num < p.drift.den) &&
  decide (cs.map (fun c => c.id) = List.range cs.length) &&
  cs.any (fun c => c.target) && cs.all (safe p)

theorem every_pair (p : Policy) (cs : List Cell) (h : covers p cs = true)
    (c : Cell) (hc : c ∈ cs) (r : Pair) (hr : r ∈ c.observations) :
    c.observations.length = p.pairs ∧ within (drift c) p.drift = true ∧ acceptable c r = true := by
  simp only [covers, Bool.and_eq_true] at h
  have s := List.all_eq_true.mp h.2 c hc
  simp only [safe, Bool.and_eq_true, decide_eq_true_eq] at s
  exact ⟨s.1.1.1.1, s.1.2, List.all_eq_true.mp s.2 r hr⟩

/-- Work in natural units (bytes, operations or launches), capacity per ms,
    and the exact time needed at that capacity in shared integral ticks. -/
structure Resource where
  work : Ratio
  rate : Ratio
  ticks : Nat

def demand (unit : Nat) (r : Resource) := r.work.num * r.rate.den * unit
def capacity (r : Resource) := r.rate.num * r.work.den

def pricedResource (unit : Nat) (r : Resource) : Bool :=
  decide (0 < unit ∧ 0 < r.rate.den ∧ 0 < capacity r ∧
          demand unit r = r.ticks * capacity r)

structure Price where
  resources : List Resource
  floor : Nat

def priced (unit : Nat) (v : Price) : Bool :=
  decide (0 < v.floor) && v.resources.any (fun r => decide (r.ticks = v.floor)) &&
  v.resources.all (fun r => pricedResource unit r && decide (r.ticks ≤ v.floor))

theorem lower_bound (unit : Nat) (v : Price) (h : priced unit v = true) (time : Nat)
    (limits : ∀ r ∈ v.resources, demand unit r ≤ time * capacity r) : v.floor ≤ time := by
  simp only [priced, Bool.and_eq_true] at h
  obtain ⟨r, mem, atFloor⟩ := List.any_eq_true.mp h.1.2
  have ok := List.all_eq_true.mp h.2 r mem
  simp only [pricedResource, Bool.and_eq_true, decide_eq_true_eq] at ok
  have htime := limits r mem
  rw [ok.1.2.2.2, of_decide_eq_true atFloor] at htime
  exact Nat.le_of_mul_le_mul_right htime ok.1.2.2.1

structure Gap where
  cell : Nat
  unit : Nat
  current : Price
  measured : Nat
  available : Nat
  consistent : Bool
  budget : Nat
  alternatives : List Price

def ranked (unit : Nat) : List Price → Bool
  | [] => true
  | p :: ps => priced unit p && ps.all (fun q => decide (p.floor ≤ q.floor)) && ranked unit ps

theorem ranked_price (unit : Nat) (ps : List Price) (ok : ranked unit ps = true) :
    ∀ v ∈ ps, priced unit v = true := by
  induction ps with
  | nil => simp
  | cons p ps ih =>
    simp only [ranked, Bool.and_eq_true] at ok
    intro v mem
    rcases List.mem_cons.mp mem with h | h
    · subst v
      exact ok.1.1
    · exact ih ok.2 v h

structure Menu where
  unit : Nat
  current : Price
  options : List Price

def checkedMenu (m : Menu) : Bool := priced m.unit m.current && ranked m.unit m.options

/-- A lower floor is a reason to test a path. It is no guarantee of runtime speed. -/
theorem best_offered (m : Menu) (h : checkedMenu m = true)
    (first : Price) (tail : List Price) (hs : m.options = first :: tail) :
    ∀ v ∈ m.options, first.floor ≤ v.floor := by
  simp only [checkedMenu, hs, ranked, Bool.and_eq_true] at h
  intro v mem
  rw [hs] at mem
  rcases List.mem_cons.mp mem with hv | hv
  · subst v
    exact Nat.le_refl _
  · exact of_decide_eq_true (List.all_eq_true.mp h.2.1.2 v hv)

def Modeled (ms : List Menu) : Prop :=
  ms.all checkedMenu = true ∧
  (∀ m ∈ ms, ∀ v ∈ m.current :: m.options, ∀ time,
     (∀ r ∈ v.resources, demand m.unit r ≤ time * capacity r) → v.floor ≤ time) ∧
  (∀ m ∈ ms, ∀ first tail, m.options = first :: tail → ∀ v ∈ m.options, first.floor ≤ v.floor)

theorem priceModels (ms : List Menu) (h : ms.all checkedMenu = true) : Modeled ms := by
  refine ⟨h, ?_, ?_⟩
  · intro m hm v hv time
    have ok := List.all_eq_true.mp h m hm
    simp only [checkedMenu, Bool.and_eq_true] at ok
    apply lower_bound
    rcases List.mem_cons.mp hv with he | he
    · subst v
      exact ok.1
    · exact ranked_price m.unit m.options ok.2 v he
  · intro m hm
    exact best_offered m (List.all_eq_true.mp h m hm)

def soundGap (g : Gap) : Bool :=
  priced g.unit g.current && ranked g.unit g.alternatives &&
  (if g.consistent then decide (g.measured = g.current.floor + g.available)
   else decide (g.measured < g.current.floor ∧ g.available = 0))

/-- A modeled step must use the median of this cell's actual reference
    readings. Its time budget must be exactly the tightest permitted one. -/
def matchesCell (g : Gap) (c : Cell) : Bool :=
  let d := c.margin
  let factor : Ratio := ⟨if c.target then d.den - d.num else d.den + d.num, d.den⟩
  let bases := c.observations.map Pair.baseline
  let ref := medianEven bases
  let marks := match c.prior with
    | none => bases
    | some prev => prev.absolute :: bases.map (fun b => multiply b prev.best)
  let budgets := marks.map (fun b => multiply b factor)
  let b : Ratio := ⟨g.budget, g.unit⟩
  decide (c.higher = false ∧ ref.den > 0 ∧ g.measured * ref.den = g.unit * ref.num) &&
  budgets.all (within b) && budgets.any (fun t => within t b)

def reported (cs : List Cell) (g : Gap) : Bool :=
  soundGap g && (match cs[g.cell]? with
                 | none => false
                 | some c => matchesCell g c)

/-- Under unchanged resource costs, the recorded headroom bounds savings for
    any implementation whose time is at least each one of those costs. -/
theorem savings_bound (g : Gap) (h : soundGap g = true) (ok : g.consistent = true)
    (time : Nat) (limits : ∀ r ∈ g.current.resources, demand g.unit r ≤ time * capacity r) :
    g.measured ≤ time + g.available := by
  simp only [soundGap, Bool.and_eq_true, ok, ite_true, decide_eq_true_eq] at h
  have := lower_bound g.unit g.current h.1.1 time limits
  omega

/-- A budget below even one necessary resource cost cannot be met under
    these assumptions. This also applies to the supplied alternative recipes. -/
theorem over_budget (g : Gap) (ok : soundGap g = true)
    (v : Price) (mem : v ∈ g.current :: g.alternatives) (ht : g.budget < v.floor)
    (time : Nat) (limits : ∀ r ∈ v.resources, demand g.unit r ≤ time * capacity r) :
    g.budget < time := by
  simp only [soundGap, Bool.and_eq_true] at ok
  apply Nat.lt_of_lt_of_le ht (lower_bound g.unit v ?_ time limits)
  rcases List.mem_cons.mp mem with he | he
  · subst v
    exact ok.1.1
  · exact ranked_price g.unit g.alternatives ok.1.2 v he

def Certified (p : Policy) (cs : List Cell) (gs : List Gap) : Prop :=
  covers p cs = true ∧ gs.all (reported cs) = true ∧
  (∀ c ∈ cs, ∀ r ∈ c.observations, acceptable c r = true) ∧
  (∀ g ∈ gs, g.consistent = true → ∀ time,
    (∀ r ∈ g.current.resources, demand g.unit r ≤ time * capacity r) → g.measured ≤ time + g.available) ∧
  (∀ g ∈ gs, ∀ v ∈ g.current :: g.alternatives, g.budget < v.floor → ∀ time,
    (∀ r ∈ v.resources, demand g.unit r ≤ time * capacity r) → g.budget < time)

theorem certify (p : Policy) (cs : List Cell) (gs : List Gap)
    (h : covers p cs = true) (hg : gs.all (reported cs) = true) : Certified p cs gs := by
  refine ⟨h, hg, ?_, ?_, ?_⟩
  · intro c hc r hr
    exact (every_pair p cs h c hc r hr).2.2
  · intro g mem
    exact savings_bound g (Bool.and_eq_true_iff.mp (List.all_eq_true.mp hg g mem)).1
  · intro g mem
    exact over_budget g (Bool.and_eq_true_iff.mp (List.all_eq_true.mp hg g mem)).1

end GpuLab
