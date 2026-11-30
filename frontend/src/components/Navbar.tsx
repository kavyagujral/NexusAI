import React from 'react';
import { Layers } from 'lucide-react';

interface NavbarProps {
  onOpenUpload?: () => void;
  activeVideoCount?: number;
}

export const Navbar: React.FC<NavbarProps> = () => {
  return (
    <header className="sticky top-0 z-40 w-full border-b border-white/[0.06] bg-surface-950/70 backdrop-blur-2xl">
      <div className="max-w-7xl mx-auto px-4 sm:px-6 lg:px-8 h-[60px] flex items-center justify-between">

        {/* Logo */}
        <div className="flex items-center space-x-3">
          <div className="relative h-9 w-9">
            <div className="absolute inset-0 rounded-xl bg-gradient-to-br from-nexus-500 to-indigo-500 opacity-20 blur-sm" />
            <div className="relative h-9 w-9 rounded-xl bg-gradient-to-br from-nexus-600 via-indigo-500 to-cyan-400 p-px">
              <div className="h-full w-full bg-surface-950 rounded-[11px] flex items-center justify-center">
                <Layers className="h-4.5 w-4.5 text-nexus-300" style={{ width: 18, height: 18 }} />
              </div>
            </div>
          </div>
          <div>
            <div className="flex items-center gap-2">
              <span className="font-extrabold text-[17px] tracking-tight text-white">
                Nexus
              </span>
              <span className="px-2 py-0.5 text-[9px] font-bold tracking-widest uppercase rounded-full bg-nexus-500/15 text-nexus-300 border border-nexus-500/25 leading-none pt-[3px]">
                RAG
              </span>
            </div>
            <p className="text-[11px] text-slate-500 hidden sm:block leading-none mt-0.5">
              Spatiotemporal Multimodal Engine
            </p>
          </div>
        </div>

        {/* Right side - cleaned as status pills moved to hero and upload button removed */}
        <div className="flex items-center gap-3">
        </div>
      </div>
    </header>
  );
};
