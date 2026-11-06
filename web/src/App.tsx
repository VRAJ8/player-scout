import { AnimatePresence, MotionConfig } from 'motion/react'
import { lazy, Suspense } from 'react'
import { BrowserRouter, Route, Routes, useLocation } from 'react-router'
import { Backdrop, Footer, Nav, ScrollToTop, SmoothScroll } from './components/shell'
import { DataProvider } from './data/DataProvider'

// Each page is its own chunk: the landing page's GSAP, the universe's d3 and
// the player page's visuals load only where they're used.
const Landing = lazy(() => import('./pages/Landing'))
const Explore = lazy(() => import('./pages/Explore'))
const Player = lazy(() => import('./pages/Player'))
const Universe = lazy(() => import('./pages/Universe'))
const Writeup = lazy(() => import('./pages/Writeup'))
const Daily = lazy(() => import('./pages/Daily'))
const NotFound = lazy(() => import('./pages/NotFound'))

// Pages cross-fade on route changes -- including from one player to another,
// since the key is the path. Filter changes live in the query string and
// don't remount the page.
function AnimatedRoutes() {
  const location = useLocation()
  return (
    <AnimatePresence mode="wait">
      <Suspense key={location.pathname} fallback={null}>
        <Routes location={location}>
          <Route path="/" element={<Landing />} />
          <Route path="/explore" element={<Explore />} />
          <Route path="/universe" element={<Universe />} />
          <Route path="/player/:id" element={<Player />} />
          <Route path="/player-or-team" element={<Writeup />} />
          <Route path="/daily" element={<Daily />} />
          <Route path="*" element={<NotFound />} />
        </Routes>
      </Suspense>
    </AnimatePresence>
  )
}

export default function App() {
  return (
    <MotionConfig reducedMotion="user">
      <DataProvider>
        <BrowserRouter>
          <SmoothScroll>
            <Backdrop />
            <Nav />
            <ScrollToTop />
            <AnimatedRoutes />
            <Footer />
          </SmoothScroll>
        </BrowserRouter>
      </DataProvider>
    </MotionConfig>
  )
}
