// "What the checks caught": the bugs that produced confident, plausible,
// wrong results, and what now stops each one coming back (NOTES.md has the
// full record). On wide screens the row of files scrolls sideways as the page
// scrolls down, the section held in place with position: sticky; on phones
// and under reduced motion it's a plain swipeable row.
import { useLenis } from 'lenis/react'
import { useLayoutEffect, useRef } from 'react'
import { gsap, ScrollTrigger } from './scroll'

type Case = { stat: string; unit: string; title: string; saw: string; was: string; now: string }

const CASES: Case[] = [
  {
    stat: '20 Jan', unit: '2026', title: 'The source that went hollow',
    saw: 'Every FBref page still loaded, with every player’s row present.',
    was: 'Opta had ended FBref’s data deal. Every advanced stat cell was empty, so scrapers returned blank data without an error.',
    now: 'Rebuilt on WhoScored’s event data. A quality gate fails the pipeline on empty or hollow features.',
  },
  {
    stat: '0', unit: 'through balls', title: 'Nobody played a through ball',
    saw: 'Through balls were zero for every player in Europe.',
    was: 'The parser looked for Opta’s “ThroughBall”. The data spells it “Throughball”.',
    now: 'The gate now fails on any feature that holds one value for every player.',
  },
  {
    stat: '34', unit: 'wingers missing', title: 'The wingers who vanished',
    saw: 'Kvaratskhelia, Doué and Gruda weren’t in the index.',
    was: 'WhoScored’s codes for wide forwards in a front three mapped to no role, so those players silently dropped out.',
    now: 'An unmapped position code stops the pipeline.',
  },
  {
    stat: '99.4%', unit: 'identical', title: 'Counted twice',
    saw: 'Shot assists and key passes both fed the model.',
    was: 'They were the same number for 99.4% of players, so one trait counted double.',
    now: 'Shot assists are out, and Understat’s open-play xA is in. A test keeps it that way.',
  },
  {
    stat: '6/10', unit: 'set-piece takers', title: 'The set-piece cluster',
    saw: 'Six of Declan Rice’s ten closest matches were heavy set-piece takers.',
    was: 'Crosses and key passes included corners and free kicks, but who takes them is the coach’s call, not style.',
    now: 'Creation counts are open play only, and set pieces get their own profile. Three of ten now.',
  },
  {
    stat: '78', unit: 'players flipping', title: 'One match flips a role',
    saw: 'Players jumped between holding and central midfield from week to week.',
    was: '78 of 1,346 players oscillated, because a single start tipped a near-tie.',
    now: 'A near-tie goes to his career role. 47 still move: the ones who genuinely split their time.',
  },
  {
    stat: '0.71', unit: 'similarity', title: 'The cameo that looked like anyone',
    saw: 'Nahuel Estévez topped Declan Rice’s list.',
    was: 'He had 466 minutes from 3 starts and 12 cameos. Per-90 rates from cameos are noise.',
    now: 'A player now needs 5 starts in his window, not just minutes.',
  },
  {
    stat: '6e-8', unit: 'apart', title: 'Browser vs Python',
    saw: 'The in-browser engine disagreed with Python on a handful of lists.',
    was: 'Rounding. Weights at 6 decimals broke an exact tie, and 6-decimal vectors swapped two players 0.00000006 apart.',
    now: 'Full-precision weights and 9-decimal vectors. All 9,260 real answers are identical, and CI checks a synthetic league.',
  },
]

export function CaseFiles() {
  const section = useRef<HTMLElement>(null)
  const track = useRef<HTMLDivElement>(null)
  useLenis(() => ScrollTrigger.update())

  useLayoutEffect(() => {
    const mm = gsap.matchMedia()
    mm.add('(min-width: 900px) and (prefers-reduced-motion: no-preference)', () => {
      const sec = section.current!, row = track.current!
      sec.classList.add('scrub')
      // slide until the last file sits at the page margin, not the screen edge
      const distance = () => {
        const pad = parseFloat(getComputedStyle(row).paddingRight) || 0
        return Math.max(0, (row.firstElementChild as HTMLElement).offsetWidth - (row.clientWidth - 2 * pad))
      }
      // The section is as tall as the sideways distance, plus a screen to hold it in.
      const size = () => { sec.style.height = `${window.innerHeight + distance()}px` }
      size()
      ScrollTrigger.addEventListener('refreshInit', size)
      const tween = gsap.to(row.firstElementChild, {
        x: () => -distance(),
        ease: 'none',
        scrollTrigger: { trigger: sec, start: 'top top', end: 'bottom bottom', scrub: 0.6, invalidateOnRefresh: true },
      })
      return () => {
        ScrollTrigger.removeEventListener('refreshInit', size)
        tween.scrollTrigger?.kill()
        tween.kill()
        sec.style.height = ''
        sec.classList.remove('scrub')
      }
    })
    return () => mm.revert()
  }, [])

  return (
    <section className="cases" ref={section} aria-labelledby="cases-title">
      <div className="cases-stick">
        <header className="cases-head wrap">
          <p className="eyebrow">What the checks caught</p>
          <h2 id="cases-title" className="cases-title">Confident, plausible, and wrong.</h2>
          <p className="muted">
            Eight times the results looked fine and weren’t. Each one now has a check that fails loudly,
            and a test that fails if it comes back.
          </p>
        </header>
        <div className="cases-track" ref={track}>
          <ol className="cases-row">
            {CASES.map((c, i) => (
              <li key={c.title} className="case panel">
                <span className="case-n">Case {String(i + 1).padStart(2, '0')}</span>
                <p className="case-stat"><span className="num">{c.stat}</span><small>{c.unit}</small></p>
                <h3>{c.title}</h3>
                <dl>
                  <dt>What it looked like</dt><dd>{c.saw}</dd>
                  <dt>What it was</dt><dd>{c.was}</dd>
                  <dt>What guards it now</dt><dd>{c.now}</dd>
                </dl>
              </li>
            ))}
          </ol>
        </div>
      </div>
    </section>
  )
}
