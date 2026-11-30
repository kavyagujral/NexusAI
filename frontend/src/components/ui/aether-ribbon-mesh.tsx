'use client';

import React, { useEffect, useRef } from 'react';

class Particle {
    x: number;
    y: number;
    vx: number;
    vy: number;
    life: number;
    maxLife: number;
    size: number;
    color: string;

    constructor(x: number, y: number, color: string) {
        this.x = x;
        this.y = y;
        this.vx = (Math.random() - 0.5) * 2;
        this.vy = (Math.random() - 0.5) * 2;
        this.maxLife = 80 + Math.random() * 60;
        this.life = this.maxLife;
        this.size = 1 + Math.random() * 2;
        this.color = color;
    }

    update() {
        this.x += this.vx;
        this.y += this.vy;
        this.life -= 1;
        this.vx *= 0.98;
        this.vy *= 0.98;
    }

    draw(ctx: CanvasRenderingContext2D) {
        if (this.life <= 0) return;
        ctx.globalAlpha = this.life / this.maxLife;
        ctx.fillStyle = this.color;
        ctx.beginPath();
        ctx.arc(this.x, this.y, this.size, 0, Math.PI * 2);
        ctx.fill();
        ctx.globalAlpha = 1.0;
    }
}

export interface AetherRibbonMeshProps {
    className?: string;
    children?: React.ReactNode;
    asBackground?: boolean;
}

export default function AetherRibbonMesh({
    className = '',
    children,
    asBackground = false,
}: AetherRibbonMeshProps) {
    const canvasRef = useRef<HTMLCanvasElement | null>(null);

    useEffect(() => {
        const canvas = canvasRef.current;
        if (!canvas) return;

        const ctx = canvas.getContext('2d', { alpha: true });
        if (!ctx) return;

        let animationFrameId: number;
        let width = 0;
        let height = 0;

        const mouse = { x: 0, y: 0, targetX: 0, targetY: 0, active: false };
        const particles: Particle[] = [];
        const clickRipple = { x: 0, y: 0, radius: 0, maxRadius: 400, speed: 14 };

        const updateSize = () => {
            const dpr = Math.min(window.devicePixelRatio || 1, 2);
            // For fixed/full-page usage, measure window; otherwise measure parent
            const isFixed = canvas.classList.contains('fixed') ||
                getComputedStyle(canvas).position === 'fixed';
            const parent = canvas.parentElement;
            const rect = (!isFixed && parent)
                ? parent.getBoundingClientRect()
                : { width: window.innerWidth, height: window.innerHeight };
            width = rect.width > 0 ? rect.width : window.innerWidth;
            height = rect.height > 0 ? rect.height : window.innerHeight;

            canvas.width = Math.floor(width * dpr);
            canvas.height = Math.floor(height * dpr);
            canvas.style.width = `${width}px`;
            canvas.style.height = `${height}px`;
            ctx.setTransform(1, 0, 0, 1, 0, 0);
            ctx.scale(dpr, dpr);
        };

        const handlePointerMove = (e: MouseEvent | TouchEvent) => {
            const rect = canvas.getBoundingClientRect();
            const clientX = 'touches' in e ? e.touches[0].clientX : e.clientX;
            const clientY = 'touches' in e ? e.touches[0].clientY : e.clientY;
            mouse.targetX = clientX - rect.left - width / 2;
            mouse.targetY = clientY - rect.top - height / 2;
            mouse.active = true;
        };

        const handlePointerLeave = () => {
            mouse.targetX = 0;
            mouse.targetY = 0;
            mouse.active = false;
        };

        const handlePointerDown = (e: MouseEvent | TouchEvent) => {
            const rect = canvas.getBoundingClientRect();
            const clientX = 'touches' in e ? e.touches[0].clientX : e.clientX;
            const clientY = 'touches' in e ? e.touches[0].clientY : e.clientY;

            clickRipple.x = clientX - rect.left;
            clickRipple.y = clientY - rect.top;
            clickRipple.radius = 0;

            const pColor = 'rgba(96, 165, 250, 0.9)';
            for (let i = 0; i < 30; i++) {
                particles.push(new Particle(clickRipple.x, clickRipple.y, pColor));
            }
        };

        updateSize();
        const resizeObserver = new ResizeObserver(() => {
            updateSize();
        });
        if (canvas.parentElement) {
            resizeObserver.observe(canvas.parentElement);
        }

        window.addEventListener('resize', updateSize);
        window.addEventListener('mousemove', handlePointerMove);
        window.addEventListener('touchmove', handlePointerMove, { passive: true });
        window.addEventListener('mouseleave', handlePointerLeave);
        window.addEventListener('mousedown', handlePointerDown);
        window.addEventListener('touchstart', handlePointerDown, { passive: true });

        let lastTime = performance.now();
        let time = 0;

        const noise = (x: number, t: number, o: number) =>
            (Math.sin(x * 0.0012 + t * 0.25 + o) + Math.cos(x * 0.0028 - t * 0.4 + o * 2)) / 2;

        const render = (now: number) => {
            const dt = Math.min((now - lastTime) / 1000, 0.1);
            lastTime = now;
            time += dt * 0.85;

            // Interpolate mouse position
            const lerpFactor = 1 - Math.exp(-9 * dt);
            mouse.x += (mouse.targetX - mouse.x) * lerpFactor;
            mouse.y += (mouse.targetY - mouse.y) * lerpFactor;

            // Clear or draw background
            if (asBackground) {
                ctx.clearRect(0, 0, width, height);
            } else {
                ctx.fillStyle = '#030712';
                ctx.fillRect(0, 0, width, height);
            }

            // Render and update active particles
            for (let i = particles.length - 1; i >= 0; i--) {
                const p = particles[i];
                p.update();
                p.draw(ctx);
                if (p.life <= 0) particles.splice(i, 1);
            }

            if (clickRipple.radius < clickRipple.maxRadius) {
                clickRipple.radius += clickRipple.speed;
            }

            const layers = [
                { ribbonCount: 18, step: 4, offsetMod: 0, freqScale: 0.0035, ampScale: 55, speedScale: 1.1, primary: true },
                { ribbonCount: 12, step: 6, offsetMod: 1.2, freqScale: 0.0075, ampScale: 30, speedScale: 0.7, primary: false },
            ];

            layers.forEach((layer) => {
                ctx.globalCompositeOperation = 'source-over';

                const gradient = ctx.createLinearGradient(0, 0, width, 0);
                // Glowing cyan, vibrant electric blue, and purple gradient
                gradient.addColorStop(0, `rgba(56, 189, 248, ${layer.primary ? 0.35 : 0.12})`);
                gradient.addColorStop(0.3, `rgba(96, 165, 250, ${layer.primary ? 0.9 : 0.45})`);
                gradient.addColorStop(0.7, `rgba(129, 140, 248, ${layer.primary ? 0.85 : 0.4})`);
                gradient.addColorStop(1, `rgba(168, 85, 247, ${layer.primary ? 0.4 : 0.15})`);

                for (let r = 0; r < layer.ribbonCount; r++) {
                    const ribbonProgress = r / layer.ribbonCount;
                    const yOffset = asBackground
                        ? height * 0.15 + r * (height * 0.04) + layer.offsetMod * 20
                        : height * 0.22 + r * (height * 0.032) + layer.offsetMod * 35;
                    const baseAlpha = (1 - ribbonProgress * 0.7) * 0.9;

                    const rippleDistort =
                        clickRipple.radius < clickRipple.maxRadius
                            ? Math.sin((time * 2 + ribbonProgress * Math.PI) * 2) *
                            ((clickRipple.maxRadius / Math.max(clickRipple.radius, 1)) * 2.5)
                            : 0;

                    ctx.beginPath();

                    for (let x = 0; x <= width + layer.step; x += layer.step) {
                        const edgeEnvelope = Math.sin((x / width) * Math.PI);

                        const nFreq = 1 + noise(x, time, ribbonProgress) * 0.18;
                        const nAmp = 1 + noise(x * 2, -time, ribbonProgress * 0.5) * 0.15;

                        const wave1 =
                            Math.sin(x * (layer.freqScale * nFreq) + time * layer.speedScale + r * 0.18) *
                            (layer.ampScale * edgeEnvelope * nAmp);
                        const wave2 = Math.cos(x * 0.008 - time * 0.7 + r * 0.1) * (20 * edgeEnvelope);
                        const wave3 = Math.sin(x * 0.018 + time * 1.4) * (8 * edgeEnvelope);

                        const cursorXWorld = width / 2 + mouse.x;
                        const distToMouseX = Math.abs(x - cursorXWorld);
                        const mouseRadius = layer.primary ? 380 : 220;
                        const mouseFactor = Math.exp(-Math.pow(distToMouseX / mouseRadius, 2));
                        const mouseDisplacement =
                            Math.sin(x * 0.015 + time * 2.6) *
                            (mouseFactor * (layer.primary ? 50 : 25) * edgeEnvelope);

                        const rippleFactor = Math.exp(
                            -Math.pow(Math.abs(distToMouseX - clickRipple.radius) / (25 + rippleDistort), 2)
                        );
                        const rippleDisplacement = rippleFactor * rippleDistort * (1.8 - ribbonProgress);

                        const y =
                            yOffset +
                            wave1 +
                            wave2 +
                            wave3 +
                            mouseDisplacement +
                            rippleDisplacement +
                            mouse.y * (ribbonProgress * 0.1);

                        if (x === 0) ctx.moveTo(x, y);
                        else ctx.lineTo(x, y);

                        // Node dots
                        if (layer.primary && x % 44 === 0) {
                            ctx.fillStyle = 'rgba(129, 140, 248, 0.45)';
                            ctx.fillRect(x - 1, y - 1, 2, 2);
                        }
                    }

                    ctx.globalAlpha = baseAlpha;
                    ctx.strokeStyle = gradient;
                    ctx.lineWidth = (layer.primary ? 1.6 : 0.9) + (1 - ribbonProgress) * 0.5;
                    ctx.stroke();
                }
            });

            ctx.globalAlpha = 1.0;

            animationFrameId = requestAnimationFrame(render);
        };

        animationFrameId = requestAnimationFrame(render);

        return () => {
            cancelAnimationFrame(animationFrameId);
            resizeObserver.disconnect();
            window.removeEventListener('resize', updateSize);
            window.removeEventListener('mousemove', handlePointerMove);
            window.removeEventListener('touchmove', handlePointerMove);
            window.removeEventListener('mouseleave', handlePointerLeave);
            window.removeEventListener('mousedown', handlePointerDown);
            window.removeEventListener('touchstart', handlePointerDown);
        };
    }, [asBackground]);

    // If used as background canvas, render a bare canvas; caller controls positioning via className
    if (asBackground) {
        return (
            <canvas
                ref={canvasRef}
                className={`block pointer-events-none ${className}`}
            />
        );
    }

    // Default standalone view
    return (
        <div
            className={`relative w-full h-screen overflow-hidden select-none bg-gray-950 ${className}`}
        >
            <canvas ref={canvasRef} className="absolute inset-0 block cursor-default" />

            {children ? (
                <div className="relative z-10">{children}</div>
            ) : (
                <div className="relative z-10 flex h-full flex-col items-center justify-center text-center px-4 pointer-events-none text-white">
                    <span className="font-mono text-xs tracking-[0.3em] uppercase mb-4 text-blue-400">
                        Interactive Mesh
                    </span>
                    <h1 className="font-mono text-7xl md:text-9xl font-black tracking-tighter uppercase leading-none">
                        AETHER
                    </h1>
                    <p className="mt-6 font-mono text-xs md:text-sm max-w-lg opacity-75 leading-relaxed">
                        Superpositioned trigonometric ribbon meshes reactive to cursor deflection, noise
                        modulation, and impulse force.
                    </p>
                </div>
            )}
        </div>
    );
}
