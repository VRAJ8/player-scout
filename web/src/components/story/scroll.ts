// GSAP + ScrollTrigger, registered once. Only the landing page imports this,
// so the library ships in its chunk, not with every page.
import { gsap } from 'gsap'
import { ScrollTrigger } from 'gsap/ScrollTrigger'

gsap.registerPlugin(ScrollTrigger)

export { gsap, ScrollTrigger }
