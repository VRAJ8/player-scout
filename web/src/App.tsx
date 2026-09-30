import { AnimatePresence, MotionConfig } from 'motion/react'
import { BrowserRouter, Route, Routes, useLocation } from 'react-router'
import { Backdrop, Footer, Nav, ScrollToTop, SmoothScroll } from './components/shell'
import { DataProvider } from './data/DataProvider'
import Explore from './pages/Explore'
import Landing from './pages/Landing'
import NotFound from './pages/NotFound'
import Player from './pages/Player'
import Universe from './pages/Universe'

// Pages cross-fade on route changes -- including from one player to another,
// since the key is the path. Filter changes live in the query string and
// don't remount the page.
function AnimatedRoutes() {
  const location = useLocation()
  return (
    <AnimatePresence mode="wait">
      <Routes location={location} key={location.pathname}>
        <Route path="/" element={<Landing />} />
        <Route path="/explore" element={<Explore />} />
        <Route path="/universe" element={<Universe />} />
        <Route path="/player/:id" element={<Player />} />
        <Route path="*" element={<NotFound />} />
      </Routes>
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
