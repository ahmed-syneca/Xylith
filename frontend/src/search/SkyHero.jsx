// The Image search hero: a slow sky (Vanta "clouds", recoloured to the page's palette) with a few real
// photographs from the open collection laid over it like prints from a contact sheet. The prints sit a
// little closer than the clouds and drift a few pixels with the pointer, so the archive reads as depth.
// Vanta and three.js load only when the hero is on screen, the animation stops when it is scrolled away,
// and people who ask their system for reduced motion get a still sky and still prints.
import { useEffect, useRef } from 'react'
import { R, displayName, groupName } from './common.js'

// Vanta takes colours as numbers: a lilac sky, near-white clouds, a violet shadow and a soft accent sun.
const SKY = {
  skyColor: 0xc8b2e4, cloudColor: 0xf7f3fb, cloudShadowColor: 0x3a2754,
  sunColor: 0xe9c4f7, sunGlareColor: 0xd98af0, sunlightColor: 0xf3dcfa,
  backgroundColor: 0xfafaf8, backgroundAlpha: 1,
}
// Where each print lies: offset from the stack's centre, a slight turn, and how far it moves with the pointer.
const LAYOUT = [
  { x: -196, y: 26, r: -9, d: 6 }, { x: 172, y: 34, r: 8, d: 8 }, { x: -96, y: -44, r: -4, d: 11 },
  { x: 86, y: -30, r: 5, d: 13 }, { x: 0, y: 30, r: -1, d: 16 },
]
const still = () => typeof window !== 'undefined' && window.matchMedia('(prefers-reduced-motion: reduce)').matches

function useClouds(host) {
  useEffect(() => {
    const el = host.current
    if (!el || !window.WebGLRenderingContext) return
    const calm = still()
    let effect = null, loading = false, gone = false
    const start = async () => {
      if (effect || loading) return
      loading = true
      try {
        const [THREE, vanta] = await Promise.all([import('three'), import('vanta/dist/vanta.clouds.min.js')])
        const CLOUDS = vanta.default?.default || vanta.default  // a UMD file: the function sits one level deeper
        if (gone) return
        effect = CLOUDS({
          el, THREE, ...SKY,
          mouseControls: !calm, touchControls: !calm, gyroControls: false, mouseEase: true,
          minHeight: 200, minWidth: 200, scale: 3, scaleMobile: 12, speed: calm ? 0 : 0.9,
        })
      } catch { /* no WebGL: the hero keeps its plain sky colour */ } finally { loading = false }
    }
    const stop = () => { effect?.destroy(); effect = null }
    const seen = new IntersectionObserver(([e]) => (e.isIntersecting ? start() : stop()))
    seen.observe(el)
    return () => { gone = true; seen.disconnect(); stop() }
  }, [host])
}

export function SkyHero({ coll, prints, onOpen, children }) {
  const hero = useRef(null)
  const sky = useRef(null)
  useClouds(sky)

  // the pointer moves the prints a few pixels (CSS variables feed a transform, one update per frame)
  useEffect(() => {
    const el = hero.current
    if (!el || still()) return
    let frame = 0
    const move = e => {
      const b = el.getBoundingClientRect()
      const px = (e.clientX - b.left) / b.width - 0.5, py = (e.clientY - b.top) / b.height - 0.5
      cancelAnimationFrame(frame)
      frame = requestAnimationFrame(() => { el.style.setProperty('--px', px.toFixed(3)); el.style.setProperty('--py', py.toFixed(3)) })
    }
    const leave = () => { cancelAnimationFrame(frame); el.style.setProperty('--px', 0); el.style.setProperty('--py', 0) }
    el.addEventListener('pointermove', move)
    el.addEventListener('pointerleave', leave)
    return () => { cancelAnimationFrame(frame); el.removeEventListener('pointermove', move); el.removeEventListener('pointerleave', leave) }
  }, [])

  return <header className="rs-hero" ref={hero}>
    <div className="rs-hero-sky" ref={sky} aria-hidden="true" />
    <div className="rs-hero-text">{children}</div>
    {prints.length > 0 && <div className="rs-prints" role="group" aria-label={`Groups in ${displayName(coll)}`}>
      {prints.slice(0, LAYOUT.length).map((p, i) => {
        const at = LAYOUT[i], name = displayName(groupName(p.cluster.terms))
        return <button key={`${coll}:${p.id}`} className="rs-print" onClick={() => onOpen(p.cluster)} aria-label={`Open the group ${name}`}
          style={{ '--x': `${at.x}px`, '--y': `${at.y}px`, '--r': `${at.r}deg`, '--d': at.d, '--i': i }}>
          <img src={`${R}/collections/${coll}/assets/${p.id}/thumb`} alt="" draggable="false" />
          <span>{name}</span>
        </button>
      })}
    </div>}
  </header>
}
