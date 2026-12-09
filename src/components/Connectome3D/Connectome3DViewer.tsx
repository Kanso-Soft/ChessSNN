import React, { useEffect, useRef, useState } from 'react';
import * as THREE from 'three';
import { WebGPURenderer } from 'three/webgpu';
import { invoke } from '@tauri-apps/api/core';
import {
  Box,
  Layers,
  X,
  Play,
  Pause,
  Zap,
} from 'lucide-react';
import { ConnectomeGraphSnapshot, GraphNodeDto } from '../../types/chess';
import { useI18n } from '../../i18n';

const CLUSTER_COLORS = [
  '#38bdf8', // 0: Cyan
  '#a78bfa', // 1: Violet
  '#3dd69e', // 2: Emerald
  '#fbbf24', // 3: Amber
  '#fb7185', // 4: Rose
  '#60a5fa', // 5: Blue
  '#e879f9', // 6: Fuchsia
  '#a3e635', // 7: Lime
  '#fb923c', // 8: Orange
  '#2dd4bf', // 9: Teal
  '#818cf8', // 10: Indigo
  '#facc15', // 11: Yellow
];

interface Connectome3DViewerProps {
  onClose?: () => void;
  activeSpikeIndices?: number[];
  generation?: number;
}

export const Connectome3DViewer: React.FC<Connectome3DViewerProps> = ({
  onClose,
  activeSpikeIndices = [],
  generation,
}) => {
  const { t } = useI18n();
  const containerRef = useRef<HTMLDivElement>(null);
  const [snapshot, setSnapshot] = useState<ConnectomeGraphSnapshot | null>(null);
  const [loading, setLoading] = useState<boolean>(true);
  const [error, setError] = useState<string | null>(null);
  const [selectedCluster, setSelectedCluster] = useState<number | null>(null);
  const [autoRotate, setAutoRotate] = useState<boolean>(true);
  const [showEdges, setShowEdges] = useState<boolean>(true);
  const [gpuBackend, setGpuBackend] = useState<'webgpu' | 'webgl2'>('webgl2');

  const createGlowTexture = () => {
    const canvas = document.createElement('canvas');
    canvas.width = 64;
    canvas.height = 64;
    const ctx = canvas.getContext('2d');
    if (ctx) {
      const gradient = ctx.createRadialGradient(32, 32, 0, 32, 32, 32);
      gradient.addColorStop(0, 'rgba(255, 255, 255, 1)');
      gradient.addColorStop(0.25, 'rgba(255, 255, 255, 0.85)');
      gradient.addColorStop(0.55, 'rgba(255, 255, 255, 0.35)');
      gradient.addColorStop(0.85, 'rgba(255, 255, 255, 0.08)');
      gradient.addColorStop(1, 'rgba(255, 255, 255, 0)');
      ctx.fillStyle = gradient;
      ctx.fillRect(0, 0, 64, 64);
    }
    return new THREE.CanvasTexture(canvas);
  };

  useEffect(() => {
    let isMounted = true;
    setLoading(true);
    invoke<ConnectomeGraphSnapshot>('get_connectome_graph_snapshot', {
      sample_nodes: 8192,
      top_edges: 16384,
      sampleNodes: 8192,
      topEdges: 16384,
    })
      .then((data) => {
        if (isMounted) {
          setSnapshot(data);
          setLoading(false);
        }
      })
      .catch((err) => {
        if (isMounted) {
          setError(String(err));
          setLoading(false);
        }
      });
    return () => {
      isMounted = false;
    };
  }, [generation]);

  useEffect(() => {
    if (!containerRef.current || !snapshot) return;

    let disposed = false;
    let animationFrameId: number;
    let rendererInstance: any = null;
    let cleanupEvents: (() => void) | null = null;

    const container = containerRef.current;
    const width = container.clientWidth || 800;
    const height = container.clientHeight || 600;

    const setupScene = async () => {
      const scene = new THREE.Scene();
      scene.background = new THREE.Color(0x090b12);
      scene.fog = new THREE.FogExp2(0x090b12, 0.0012);

      const camera = new THREE.PerspectiveCamera(45, width / height, 1, 3000);
      camera.position.set(0, 25, 340);

      let renderer: any = null;
      if (typeof navigator !== 'undefined' && 'gpu' in navigator && (navigator as any).gpu) {
        try {
          const webgpuRenderer = new WebGPURenderer({ antialias: true, alpha: true });
          if (typeof webgpuRenderer.init === 'function') {
            await webgpuRenderer.init();
          }
          renderer = webgpuRenderer;
          setGpuBackend('webgpu');
        } catch (err) {
          console.warn('WebGPU init failed, falling back to WebGL:', err);
        }
      }

      if (!renderer) {
        renderer = new THREE.WebGLRenderer({ antialias: true, alpha: true });
        setGpuBackend('webgl2');
      }

      rendererInstance = renderer;

      if (disposed) {
        renderer.dispose();
        return;
      }

      renderer.setSize(width, height);
      renderer.setPixelRatio(Math.min(window.devicePixelRatio, 2));
      container.innerHTML = '';
      container.appendChild(renderer.domElement);

      const brainGroup = new THREE.Group();
      scene.add(brainGroup);

      const glowTex = createGlowTexture();

      const nodeCount = snapshot.nodes.length;
      const positions = new Float32Array(nodeCount * 3);
      const colors = new Float32Array(nodeCount * 3);

      const godPositions: number[] = [];
      const godColors: number[] = [];

      const colorObj = new THREE.Color();
      const nodeMap = new Map<number, { x: number; y: number; z: number; node: GraphNodeDto }>();
      const activeSpikeSet = new Set(activeSpikeIndices);

      snapshot.nodes.forEach((n, idx) => {
        const scale = 14.0;
        const x = n.x * scale;
        const y = n.y * scale;
        const z = n.z * scale;

        positions[idx * 3] = x;
        positions[idx * 3 + 1] = y;
        positions[idx * 3 + 2] = z;

        nodeMap.set(n.id, { x, y, z, node: n });

        const isClusterMatch = selectedCluster === null || n.cluster_id === selectedCluster;
        const baseColorHex = CLUSTER_COLORS[n.cluster_id % CLUSTER_COLORS.length];
        colorObj.set(baseColorHex);

        if (n.is_god_neuron) {
          godPositions.push(x, y, z);
          godColors.push(1.0, 0.85, 0.2);
          colorObj.set('#fde047');
        } else if (activeSpikeSet.has(n.id)) {
          colorObj.set('#38bdf8');
        } else if (!isClusterMatch) {
          colorObj.multiplyScalar(0.12);
        }

        colors[idx * 3] = colorObj.r;
        colors[idx * 3 + 1] = colorObj.g;
        colors[idx * 3 + 2] = colorObj.b;
      });

      const pointsGeometry = new THREE.BufferGeometry();
      pointsGeometry.setAttribute('position', new THREE.BufferAttribute(positions, 3));
      pointsGeometry.setAttribute('color', new THREE.BufferAttribute(colors, 3));

      const pointsMaterial = new THREE.PointsMaterial({
        size: 3.2,
        map: glowTex,
        vertexColors: true,
        transparent: true,
        opacity: 0.95,
        blending: THREE.AdditiveBlending,
        depthWrite: false,
      });

      brainGroup.add(new THREE.Points(pointsGeometry, pointsMaterial));

      if (godPositions.length > 0) {
        const godGeo = new THREE.BufferGeometry();
        godGeo.setAttribute('position', new THREE.Float32BufferAttribute(godPositions, 3));
        godGeo.setAttribute('color', new THREE.Float32BufferAttribute(godColors, 3));

        const godMat = new THREE.PointsMaterial({
          size: 7.0,
          map: glowTex,
          vertexColors: true,
          transparent: true,
          opacity: 1.0,
          blending: THREE.AdditiveBlending,
          depthWrite: false,
        });
        brainGroup.add(new THREE.Points(godGeo, godMat));
      }

      if (showEdges && snapshot.top_edges && snapshot.top_edges.length > 0) {
        const linePositions: number[] = [];
        const lineColors: number[] = [];
        const edgeColor = new THREE.Color();

        snapshot.top_edges.forEach((edge) => {
          const source = nodeMap.get(edge.source);
          const target = nodeMap.get(edge.target);
          if (!source || !target) return;

          if (
            selectedCluster !== null &&
            source.node.cluster_id !== selectedCluster &&
            target.node.cluster_id !== selectedCluster
          ) {
            return;
          }

          linePositions.push(source.x, source.y, source.z);
          linePositions.push(target.x, target.y, target.z);

          const clusterColor = CLUSTER_COLORS[source.node.cluster_id % CLUSTER_COLORS.length];
          edgeColor.set(clusterColor).multiplyScalar(0.4);

          lineColors.push(edgeColor.r, edgeColor.g, edgeColor.b);
          lineColors.push(edgeColor.r, edgeColor.g, edgeColor.b);
        });

        if (linePositions.length > 0) {
          const lineGeo = new THREE.BufferGeometry();
          lineGeo.setAttribute('position', new THREE.Float32BufferAttribute(linePositions, 3));
          lineGeo.setAttribute('color', new THREE.Float32BufferAttribute(lineColors, 3));

          const lineMat = new THREE.LineBasicMaterial({
            vertexColors: true,
            transparent: true,
            opacity: 0.35,
            blending: THREE.AdditiveBlending,
            depthWrite: false,
          });

          brainGroup.add(new THREE.LineSegments(lineGeo, lineMat));
        }
      }

      let isDragging = false;
      let previousMousePosition = { x: 0, y: 0 };
      let rotationVelocityX = 0;
      let rotationVelocityY = 0;

      const domElement = renderer.domElement;

      const onMouseDown = (e: MouseEvent) => {
        isDragging = true;
        previousMousePosition = { x: e.clientX, y: e.clientY };
      };

      const onMouseMove = (e: MouseEvent) => {
        if (!isDragging) return;
        const deltaX = e.clientX - previousMousePosition.x;
        const deltaY = e.clientY - previousMousePosition.y;

        rotationVelocityY = deltaX * 0.005;
        rotationVelocityX = deltaY * 0.005;

        brainGroup.rotation.y += rotationVelocityY;
        brainGroup.rotation.x += rotationVelocityX;

        previousMousePosition = { x: e.clientX, y: e.clientY };
      };

      const onMouseUp = () => {
        isDragging = false;
      };

      const onWheel = (e: WheelEvent) => {
        e.preventDefault();
        camera.position.z = Math.min(Math.max(camera.position.z + e.deltaY * 0.3, 100), 800);
      };

      domElement.addEventListener('mousedown', onMouseDown);
      window.addEventListener('mousemove', onMouseMove);
      window.addEventListener('mouseup', onMouseUp);
      domElement.addEventListener('wheel', onWheel, { passive: false });

      const animate = () => {
        if (disposed) return;
        animationFrameId = requestAnimationFrame(animate);

        if (autoRotate && !isDragging) {
          brainGroup.rotation.y += 0.0025;
        }

        if (!isDragging) {
          brainGroup.rotation.y += rotationVelocityY;
          brainGroup.rotation.x += rotationVelocityX;
          rotationVelocityX *= 0.92;
          rotationVelocityY *= 0.92;
        }

        renderer.render(scene, camera);
      };
      animate();

      const handleResize = () => {
        if (!container || disposed) return;
        const w = container.clientWidth;
        const h = container.clientHeight;
        camera.aspect = w / h;
        camera.updateProjectionMatrix();
        renderer.setSize(w, h);
      };
      window.addEventListener('resize', handleResize);

      cleanupEvents = () => {
        cancelAnimationFrame(animationFrameId);
        domElement.removeEventListener('mousedown', onMouseDown);
        window.removeEventListener('mousemove', onMouseMove);
        window.removeEventListener('mouseup', onMouseUp);
        domElement.removeEventListener('wheel', onWheel);
        window.removeEventListener('resize', handleResize);
        renderer?.dispose();
      };
    };

    setupScene();

    return () => {
      disposed = true;
      if (cleanupEvents) cleanupEvents();
      else rendererInstance?.dispose();
    };
  }, [snapshot, autoRotate, showEdges, selectedCluster]);

  return (
    <div className="relative w-full h-full flex flex-col bg-[#090b12] text-[#f1f3f8] overflow-hidden">
      {/* Matte Top Bar */}
      <div className="flex items-center justify-between px-5 py-3.5 bg-[#1a1e28] flex-shrink-0 gap-4">
        <div className="flex items-center gap-3 min-w-0">
          <div className="w-9 h-9 rounded-xl bg-[rgba(167,139,250,0.16)] text-[#c4b5fd] flex items-center justify-center shrink-0">
            <Box className="w-4 h-4" aria-hidden="true" />
          </div>
          <div className="min-w-0">
            <div className="flex items-center gap-2 flex-wrap">
              <h2 className="font-semibold text-[15px] text-[#f1f3f8] truncate">
                {t.view3dTitle}
              </h2>
              {snapshot && (
                <span className="text-xs font-mono px-2.5 py-0.5 rounded-full bg-[rgba(167,139,250,0.14)] text-[#c4b5fd] tnum">
                  Gen {snapshot.generation} · {snapshot.communities} {t.view3dClustersSuffix}
                </span>
              )}
              <span
                className={`text-xs font-mono px-2.5 py-0.5 rounded-full flex items-center gap-1 ${
                  gpuBackend === 'webgpu'
                    ? 'bg-[rgba(167,139,250,0.15)] text-[#c4b5fd]'
                    : 'bg-[rgba(52,211,153,0.14)] text-[#6ee7b7]'
                }`}
              >
                <Zap className="w-3 h-3" aria-hidden="true" />
                <span>{gpuBackend === 'webgpu' ? t.view3dWebGpu : 'WebGL 2.0'}</span>
              </span>
            </div>
            <p className="text-xs text-[#bcc4d4] mt-0.5 truncate">
              {t.view3dSubtitle}
            </p>
          </div>
        </div>

        {/* Actions */}
        <div className="flex items-center gap-2 shrink-0">
          <button
            type="button"
            onClick={() => setAutoRotate(!autoRotate)}
            aria-pressed={autoRotate}
            title={t.view3dRotateTitle}
            className={`ui-control h-9 px-3 rounded-xl flex items-center gap-1.5 text-xs font-semibold cursor-pointer ${
              autoRotate
                ? 'bg-[rgba(167,139,250,0.18)] text-[#c4b5fd]'
                : 'bg-white/[0.06] hover:bg-white/[0.12] text-[#bcc4d4]'
            }`}
          >
            {autoRotate ? <Pause className="w-3.5 h-3.5" aria-hidden="true" /> : <Play className="w-3.5 h-3.5" aria-hidden="true" />}
            <span>{t.view3dRotate}</span>
          </button>

          <button
            type="button"
            onClick={() => setShowEdges(!showEdges)}
            aria-pressed={showEdges}
            title={t.view3dEdgesTitle}
            className={`ui-control h-9 px-3 rounded-xl flex items-center gap-1.5 text-xs font-semibold cursor-pointer ${
              showEdges
                ? 'bg-[rgba(52,211,153,0.18)] text-[#6ee7b7]'
                : 'bg-white/[0.06] hover:bg-white/[0.12] text-[#bcc4d4]'
            }`}
          >
            <Layers className="w-3.5 h-3.5" aria-hidden="true" />
            <span>{t.view3dEdges}</span>
          </button>

          {onClose && (
            <button
              type="button"
              onClick={onClose}
              aria-label={t.view3dCloseAria}
              className="ui-control w-9 h-9 rounded-xl bg-white/[0.06] hover:bg-white/[0.12] text-[#bcc4d4] hover:text-white flex items-center justify-center cursor-pointer"
            >
              <X className="w-4 h-4" aria-hidden="true" />
            </button>
          )}
        </div>
      </div>

      {/* Main 3D Viewport */}
      <div className="relative flex-1 w-full h-full min-h-[400px]">
        {loading && (
          <div className="absolute inset-0 flex flex-col items-center justify-center bg-[#090b12]/85 z-20 backdrop-blur-sm gap-3">
            <div className="w-8 h-8 border-2 border-[#a78bfa] border-t-transparent rounded-full animate-spin" />
            <span className="text-xs text-[#c4b5fd] font-mono">
              {t.view3dBuilding}
            </span>
          </div>
        )}

        {error && (
          <div className="absolute inset-0 flex items-center justify-center p-6 text-center text-[#fda4af] text-sm z-20">
            {t.view3dLoadError} {error}
          </div>
        )}

        <div ref={containerRef} className="w-full h-full cursor-grab active:cursor-grabbing" />

        {/* Cluster Legend Overlay */}
        {snapshot && snapshot.clusters_summary && (
          <div className="absolute bottom-3.5 left-3.5 w-[270px] bg-[#13161e]/90 rounded-2xl p-3 backdrop-blur-md shadow-[0_12px_32px_rgba(0,0,0,0.45)] flex flex-col gap-2 max-h-56 overflow-y-auto z-10">
            <div className="flex items-center justify-between text-xs font-semibold text-[#f1f3f8]">
              <span>{t.view3dClustersHeader}</span>
              {selectedCluster !== null && (
                <button
                  type="button"
                  onClick={() => setSelectedCluster(null)}
                  className="ui-control px-2 py-0.5 rounded-lg bg-[rgba(167,139,250,0.16)] text-[#c4b5fd] text-xs font-semibold cursor-pointer"
                >
                  {t.view3dClustersAll}
                </button>
              )}
            </div>

            <div className="flex flex-col gap-1">
              {snapshot.clusters_summary.map((c) => {
                const color = CLUSTER_COLORS[c.id % CLUSTER_COLORS.length];
                const isSelected = selectedCluster === c.id;
                return (
                  <button
                    type="button"
                    key={c.id}
                    onClick={() => setSelectedCluster(isSelected ? null : c.id)}
                    aria-pressed={isSelected}
                    className={`ui-control flex items-center justify-between px-2.5 py-1.5 rounded-lg text-xs text-left cursor-pointer ${
                      isSelected
                        ? 'bg-[rgba(167,139,250,0.18)] text-[#f1f3f8] font-semibold'
                        : 'hover:bg-white/[0.06] text-[#bcc4d4] hover:text-[#f1f3f8]'
                    }`}
                  >
                    <div className="flex items-center gap-2 min-w-0 truncate">
                      <span
                        className="w-2.5 h-2.5 rounded-full shrink-0"
                        style={{ backgroundColor: color }}
                        aria-hidden="true"
                      />
                      <span className="truncate">{c.label || t.view3dClusterFallback(c.id)}</span>
                    </div>
                    <span className="font-mono text-xs text-[#929cb0] shrink-0 ml-2 tnum">
                      {c.kenyon_cells} KC
                    </span>
                  </button>
                );
              })}
            </div>
          </div>
        )}

        {/* Controls Hint */}
        <div className="absolute top-3.5 right-3.5 bg-[#13161e]/85 px-3 py-1.5 rounded-xl text-xs text-[#bcc4d4] backdrop-blur-md pointer-events-none">
          {t.view3dControlsHint}
        </div>
      </div>
    </div>
  );
};
