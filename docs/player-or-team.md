# Player or team? What a football similarity engine actually measures

*Vraj Patel · October 2026 · [playslike.vercel.app](https://playslike.vercel.app) · [code](../README.md)*

When a starter leaves, a recruitment department asks one question before
any other: who else does his job? I built player-scout to answer it. Give it
a player and it finds the players in Europe's top five leagues who play most
like him, built from every pass, carry, tackle and shot with its pitch
coordinates.

There is an obvious way for that to go wrong. A player's numbers are made
inside a team. Arsenal's centre-backs carry the ball, and lose it, far more
than Liverpool's, because Arsenal ask them to. A Barcelona midfielder
completes passes at a rate a relegation side's midfielder never could,
whoever he is. If a similarity engine mostly measures the team, "players
like him" quietly becomes "players in teams like his", and a club that
signs one has bought a system, not a player.

So does it measure the player or his team? From three completed seasons of
data, the short answer:

- **Mostly the player.** Build the engine on one season, then on the next,
  separately. A player who changed club in between still picks out his old
  self first among about 370 players in his role 11% of the time, 37 times
  more often than chance. Over whole seasons his old self is in his top 5
  40% of the time.
- **Partly the team.** Changing club halves how often a player finds
  himself: 22% to 11% over 15 matches, 43% to 20% over a season. And the way
  his profile changes points toward his new club's players.
- **The team lives in specific traits.** How much a player passes, how
  accurately, and where on the pitch he gets the ball all follow the team.
  Take-ons, crosses, passes into the box, key passes, tackles and fouls won
  go with the player.
- **Defenders carry the most team, wingers the least.** Over a season,
  centre-backs who moved found themselves 8% of the time against 32% for
  those who stayed. Wingers who moved found themselves nearly as often as
  wingers who stayed, 45% against 51% (only 20 of them over a season, but
  15-match windows agree).
- **Taking the team out is harder than it looks.** Both attempts either
  cost the players who stayed, or beat the benchmark while failing a
  football eye test.

The rest of this piece is how I got there, including two attempts to take
the team out that didn't make it, and why the more impressive one failed.

## The engine being tested

Each player is described by 36 features in nine trait groups (passing
volume, progression, creation, carrying, shooting, defending, aerial,
positioning, discipline). They come from WhoScored's Opta event streams,
with expected goals and assists from my own model, trained on the same
events' shots, over his last 15 matches. Counts are summed
across those matches and divided by minutes once. Small samples are pulled
toward the role's average by an amount estimated from the data. Set pieces
are left out, because who takes them is the coach's call. Each feature then
becomes a percentile within his role (centre-backs against centre-backs,
wingers against wingers), centred at zero, with each trait group weighted
equally. Similarity is the cosine between two players' vectors.

Nothing in it knows which team a player plays for. Almost everything in it
is shaped by that team.

## The test: can a player find himself?

There is no labelled dataset of "players who play alike" to check an engine
against. There is one thing we know for certain: a player plays like
himself. That gives a test.

Build the index on one season's data alone (each player's last 15 matches
of it) and on the next season's alone. For each player in both, with the
same main role, rank his later profile against every earlier profile in his
role. If the engine measures the player, his own old profile should come
out near the top.

On its own that proves little. A player who stays at his club keeps his
teammates, his coach and his system, so finding himself could just be
finding his team. The players who changed club are the experiment: the same
player, a different team. The ones who stayed are the comparison. The gap
between the two is the team's share.

I ran it on both changes of season the data covers (2023/24 to 2024/25,
and 2024/25 to 2025/26) and pooled them: 1,286 players who stayed and 352
who moved, ranked within pools of about 370 players per role. By chance, a
player's old self would come first 0.3% of the time and land around 185th.

Two caveats before the numbers. Movers aren't a random sample: they differ
from stayers in role, age and career stage, and only players whose main
role held across the move are compared. And stayers don't keep everything:
squads turn over and coaches leave. Both make the comparison rougher, not
wrong.

## What it found

Over each player's last 15 matches of each season:

| | players | old self first | in top 5 | in top 10 | median rank |
|---|---:|---:|---:|---:|---:|
| stayed at his club | 1,286 | 22% | 45% | 57% | 7th |
| changed club | 352 | 11% | 29% | 40% | 19th |
| · within his league | 185 | 9% | 34% | 45% | 15th |
| · to another league | 167 | 13% | 24% | 35% | 28th |
| by chance | | 0.3% | 1.7% | 3.4% | ~185th |

Over his last 38 matches of each season (900+ minutes and 10+ starts, so
fewer players qualify, ranked in pools of about 310):

| | players | old self first | in top 5 | in top 10 | median rank |
|---|---:|---:|---:|---:|---:|
| stayed at his club | 1,069 | 43% | 68% | 78% | 2nd |
| changed club | 234 | 20% | 40% | 52% | 9th |
| · within his league | 131 | 24% | 44% | 62% | 7th |
| · to another league | 103 | 15% | 34% | 39% | 17th |
| by chance | | 0.3% | 1.6% | 3.2% | ~155th |

<!-- figure: curve -->

Four things stand out.

**Both groups are far above chance.** The engine mostly measures the
player. Kylian Mbappé's first season at Real Madrid picks out his last at
PSG first among 246 strikers, at a similarity of 0.95. Nicolai Remberg
(Holstein Kiel to Hamburg) and Martín Zubimendi (Real Sociedad to
Arsenal, 7th of 162) kept their profiles too.

**Changing club halves it**, at either window, and costs close to a third
of the hit rate further down the list: in the top 10, movers manage 40%
against stayers' 57%.

**A move to another league costs about twice as much as one within a
league**: median rank 28th against 15th over 15 matches, 17th against 7th
over a season. A new league usually means a bigger change of team style,
as well as new opponents and a new tempo.

**A longer window doubles the hit rate for both groups** (22% to 43% for
stayers, 11% to 20% for movers). Over 15 matches, a lot of what looks like "not himself" is
noise. That matters for how a profile should be read, and comes up again
below.

The role a player plays changes the picture most. Over whole seasons,
where the samples allow:

| role | stayed: first / median rank | moved: first / median rank | movers |
|---|---:|---:|---:|
| centre-back | 32% / 3rd | 8% / 23rd | 63 |
| full-back | 43% / 2nd | 16% / 10th | 62 |
| striker | 40% / 2nd | 21% / 4th | 48 |
| central midfielder | 46% / 2nd | 28% / 6th | 32 |
| winger | 51% / 1st | 45% / 2nd | 20 |

The 15-match windows agree that defenders travel worst and wingers best:
centre-backs who moved have a median rank of 43rd, against 12th for those
who stayed, while wingers who moved find themselves 27% of the time against
24% for those who stayed. Among the most-played movers, the ones who
changed most are almost all defenders. Adrien Truffert (Rennes to
Bournemouth) put his old self 163rd of 370 full-backs; Maxence Lacroix
(Wolfsburg to Crystal Palace) 144th of 428 centre-backs; Nikola Milenković
(Fiorentina to Nottingham Forest) 140th; Jay Idzes (Venezia to Sassuolo)
114th. A defender's profile is largely how he passes and where he stands,
and how much of the ball his team has, how high its line is and how it
builds up are the coach's decisions. A winger's profile is beating a man,
crossing, and where he receives the ball, and that comes with him.

## Where the team lives

To see which traits belong to the team, take each feature on its own and
correlate a player's percentile in one season with the next (a rank
correlation). A trait that belongs to the player should hold as well for
movers as for stayers. A trait that belongs to the team should hold for
stayers, who kept the team, and drop for movers.

<!-- figure: traits -->

| trait group | stayers | movers | drop |
|---|---:|---:|---:|
| passing volume | 0.71 | 0.46 | 0.24 |
| positioning | 0.56 | 0.39 | 0.17 |
| progression | 0.57 | 0.43 | 0.14 |
| shooting | 0.47 | 0.38 | 0.09 |
| carrying | 0.40 | 0.34 | 0.07 |
| discipline | 0.56 | 0.50 | 0.06 |
| aerial | 0.53 | 0.48 | 0.06 |
| defending | 0.44 | 0.39 | 0.05 |
| creation | 0.36 | 0.32 | 0.04 |

<!-- /figure -->

Feature by feature, the biggest drops are pass accuracy (0.73 for stayers,
0.43 for movers), the share of touches in the middle third (0.59 to 0.32),
passes into the final third (0.64 to 0.38), the share of long balls (0.70
to 0.46) and passes per 90 (0.76 to 0.53). The features that don't drop at
all are key passes (0.39 and 0.40), passes into the box (0.50 and 0.49),
fouls won (0.60 and 0.59), take-ons (0.64 and 0.61), crosses (0.59 and
0.55), tackles (0.48 and 0.46) and expected assists from open play (0.34
and 0.32).

Any coach would recognise the split. The system decides how much of the
ball a player gets, where he gets it, and how safely he is asked to use it.
What he does with it is his own: beat a man, cross, slide the pass into the
box, win the foul. (A trait that holds weakly for everyone, like key
passes at 0.39, is noisy over 15 matches. But it isn't any noisier for
movers, so the noise isn't the team.)

**Movers become their new team.** For each mover, take the direction his
profile changed. Then take the direction from his old club's players in
his role to his new club's, both measured in the earlier season, with him
left out. If the team didn't matter, the two directions would be unrelated
(a cosine around 0). They aren't. The mean cosine is 0.15 and it is
positive for 75% of 248 movers. With clubs shuffled at random between
movers in the same role it is 0.01, and 95% of shuffles fall between −0.05
and 0.07. Over whole seasons it is 0.16 against 0.01. A player who moves
starts to look like his new teammates. Antoine Semenyo (Bournemouth to
Manchester City) still ranks his old self 23rd of 221 wingers, but the
earlier profile his new one sits closest to is Omar Marmoush's, at City.

<!-- figure: examples -->

## Trying to take the team out

If the team shows up in specific traits, the natural next step is to
measure those traits relative to the team. I tried two ways, both while the
engine still took its expected goals from Understat, when movers found
themselves 10% of the time rather than 11%.

**Measure passing against teammates.** Passes per 90 became a player's
share of his team's passes while he was on the pitch; pass accuracy, the
share of long balls and pass length became his figure minus his teammates'
in the same matches. Movers improved a little: over both changes of season
they found themselves 12% of the time instead of 10%, with 163 ranking
better and 130 worse (a sign test gives p = 0.06). But stayers got slightly
worse (418 better, 479 worse, p = 0.045), and some of the adjusted features
travelled *worse* than the raw ones: passes as a share of the team's held
up less well across a move than plain passes per 90 (rank correlation 0.47
against 0.53). Adjusting more on top (touch positions relative to
teammates, possession-adjusted defending, shares of the team's shots)
made movers worse. Only pass length relative to teammates helped movers at
no cost to stayers. A small gain for one group, paid for by the other, in a
change that would move every list on the site: not adopted.

**Learn it.** The bigger attempt was to learn a player vector that is
invariant to his team: train an encoder so that the same player in
different stretches of matches lands close together (contrastive learning),
while an adversary tries to guess his club from the vector and the encoder
is trained to stop it (gradient reversal). The data was 11,287 "spells" of
10 consecutive matches at one club in one season, from 2,690 players, 602
of them seen at two or more clubs. Every design decision was made by
5-fold cross-validation with players kept apart between folds (splitting
spells at random would let a model memorise a player from his other
spells), on 80% of the players; the other 20% were locked away and scored
once at the end.

Three things happened, each worth more than the model.

- **A small neural network never beat the hand-built engine.** With
  about 1,700 training players it had too little data to rediscover what
  equal-weighted, within-role percentiles already encode. The adversary had
  little to fight: a separate classifier could guess a spell's club only 2
  to 3% of the time, against about 1% by chance. What moves a player's
  numbers is his team's *style*, not its badge.
- **Shortcut learning, caught in the act.** Given the team's style as an
  extra input, the model learned that "same team style" means "same
  player". Stayers found their old selves in their top 10 95% of the time
  (the engine: 71%); movers 17% (the engine: 45%). It had learned to
  recognise teams. It was only caught because movers and stayers were
  always scored separately.
- **The winner beat the benchmark and failed the eye test.** The model
  that worked was tiny and anchored: 72 learned weights that start as the
  engine's own. On cross-validation it found a mover's old self in his top
  10 3.6 points more often than the engine, and a stayer's 3.3 points more.
  On the locked test it gained 7.5 and 6.9 points in the top 5, though in
  the top 10, the measure fixed in advance, the test was too small to
  confirm a gain. Then I looked at the lists. Alphonso Davies lost Nuno
  Mendes, Cancelo and Grimaldo, the attacking full-backs, for Curtis Jones
  and Matheus Nunes. Kane's list lost goal threat. The model had learned to
  turn down exactly the
  features that swing most from one 10-match spell to the next (npxG, xA,
  big chances, progressive passes), and that attacking output is what
  makes an attacking full-back attacking. It got better at finding a
  player's old season and worse at the actual question, who plays like
  him.

That last one is Goodhart's law in miniature: the benchmark is a proxy for
the product, and a model optimised hard enough on the proxy found a way to
improve it by deleting what makes players distinct. It's also why the
project has a rule: the football eye test is the final say on any change to
the lists, and a metric gain that fails it doesn't ship.

One more thing the experiment caught, in the code rather than the model.
Players who changed club *during* a season are supposed to be left out of
the benchmark. For a while they were counted as movers, because pandas
stores a missing club as `NaN`, not `None`, and the check compared against
`None`. A test caught it; every number above is after the fix.

## The eye test, written down

"Football sense decides" is easy to say and hard to check, so I wrote it
down: [a panel of 30 judgements](../scout/football_panel.yaml) about who
should appear near the top of ten players' lists, set by football knowledge
and never taken from the engine, so it can tell the engine it's wrong.
Saka should be in Olise's top 25; Gabriel and Saliba in van Dijk's top 15;
Porro should be the closest match to Trent.

The engine has met between 14 and 21 of the 30 since I wrote them down
(the lists move with form), and the misses come in two kinds. Some are noise: Saka's 15-match window in
early 2026/27 didn't look like his seasons. Others are about what defines
a player. Trent and Porro share the trait that defines them (long, risky,
line-breaking passing, at the 93rd to 100th percentiles), but Trent rarely
tackles and Porro tackles a lot, and defending weighs as much as passing.
A scout asking for "another Trent" means the passing.

I tried seven ways of re-weighting features to fix that (five versions of
weighting each search by the player's own strengths, fixed priorities per
role, and blending form with the season), and every one lost to the
default somewhere else: boosting a complete player's strengths cost van
Dijk Rüdiger; giving strikers' shooting 2.5 times the weight made Kane's
list all finishers and lost Griezmann and Álvarez. No fixed weighting is
right, because what defines a player depends on what the scout is asking. So the
site lets the scout ask: a focus (one trait group counts three times) and
a timeframe (form over 15 matches, or the season over 38). When I added
them, in early October, the passing focus took Porro to 11th for Trent and
the season view put Saka 16th for Olise.

## A second axis, and what it can't see

Style says how a player plays, not how much it helps. So the site now also
shows an on-ball value for every player: VAEP (Decroos et al., 2019), which
rates every action by how much it changed his team's chance of scoring in
the next ten actions, net of the ball he gives away, with shots counted at
their expected-goals value. I trained it on 2023/24 and 2024/25 and judged
it on 2025/26: its probabilities are calibrated to the decile, and it ranks
"his team scores soon" better than expected threat (xT), the simpler
alternative (AUC 0.76 against 0.70 on the same passes and carries). In a
side-by-side eye test it also read football better. xT never charges a
player for losing the ball and ignores shots, so its best strikers were
ball carriers and Kane sat at the 59th percentile of strikers.

But VAEP has a blind spot that brings the team straight back. A shot is
credited with its expected-goals value *minus* the chance that already
existed before it. On a tap-in from a cutback, the cutback made the chance,
so the cutback gets the credit. Among the strikers with the most expected
goals, only 11 to 37% of it comes back to them as VAEP, and box strikers
sink: in 2025/26 Lewandowski was in the 1st percentile of strikers while
his npxG and xA were in the 96th. Much of a poacher's value is the run into
the box, which happens without the ball and isn't an event. How much a
finisher's numbers say about him depends on the service around him. The
site says so beside the number.

## Reading a profile, if you're a scout

- **Trust what he does with the ball; discount how much of it he gets.**
  Take-ons, crosses, passes into the box, key passes, tackles and fouls won
  travel with a player. Pass volume, pass accuracy and where he receives
  the ball follow the team. A 92% passer at a possession side is a
  question, not an answer.
- **A defender's profile says the most about his team.** Expect a
  centre-back's or full-back's numbers to change with the system. The parts
  of his game that travel (aerial duels, tackles, defending in general,
  which barely drops for movers) are worth more than his passing figures.
- **Wingers and central midfielders travel best.** Their profiles are the
  safest to buy on.
- **A move across leagues costs about twice as much as one within a
  league**, on top of everything else that changes.
- **Use a season, not a month.** Fifteen matches are form: a player who
  stayed at his club finds himself 22% of the time over 15 matches and 43%
  over 38. The site offers both and the season view should carry the
  decision.
- **Expect a mover to drift toward his new club.** The profile you buy is
  partly the one his old coach built, and his new coach will build another.
- **Read a striker's on-ball value beside his expected goals.** The more a
  finisher depends on service, the less his on-ball numbers say about him.

## Limits

- **Event data only.** Everything here comes from on-ball events. Off-ball
  movement, pressing shape and positioning without the ball are invisible,
  and those are among the things a team shapes most.
- **Three completed seasons, 352 movers.** Enough to see the effect
  clearly, not enough to measure it precisely for every role or kind of
  move: some roles have fewer than 20 movers over whole seasons.
- **Stayers aren't a clean control**, and movers aren't random (see above).
  The gap between them is the best available estimate of the team's share,
  not a controlled experiment.
- **One data provider.** WhoScored's event definitions are Opta's; another
  provider would draw some lines differently.

## Reproducing it

The data isn't in the repository (see [Data and terms](../README.md#data-and-terms)).
With it ingested:

```bash
python scripts/style_travel.py                     # the transfer test, 15-match windows, pooled
python scripts/style_travel.py --last-n 38 --min-minutes 900 --min-starts 10   # whole seasons
python scripts/train_embeddings.py                 # the learned embeddings (MLflow logs in mlruns/)
python scripts/football_panel.py                   # the engine against the panel
python scripts/value_eye_test.py                   # VAEP against xT, side by side
```

`scout/travel.py` holds the transfer test, `scout/retrieval.py` the
embeddings' benchmark, and `NOTES.md` the full record of every experiment,
including the ones that didn't work.
