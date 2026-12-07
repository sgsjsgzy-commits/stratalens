import type { SpecimenItem } from '../types/spatial';

export const SPECIMENS: SpecimenItem[] = [
  {
    id: 'canyon-strata',
    title: 'Canyon Strata & Escarpment',
    subtitle: 'Multi-banded sandstone/basalt cliffs, incised sinuous gorge & raking talus shadows',
    category: 'flagship',
    imageUrl: '/specimens/canyon-strata.png',
    aspectRatio: 4 / 3,
    geologyTag: 'SEDIMENTARY ESCARPMENT',
  },
  {
    id: 'impact-crater',
    title: 'Planetary Impact Crater & Rim Ridges',
    subtitle: 'Complex hypervelocity basin with terraced slump walls, central peak & radial ejecta',
    category: 'flagship',
    imageUrl: '/specimens/impact-crater.png',
    aspectRatio: 4 / 3,
    geologyTag: 'HYPERVELOCITY BASIN',
  },
  {
    id: 'stepped-amphitheater',
    title: 'Stepped Architectural Amphitheater',
    subtitle: 'Carved monolithic cavea tiers, radial klimakes stairways & peristyle colonnade plinths',
    category: 'flagship',
    imageUrl: '/specimens/stepped-amphitheater.png',
    aspectRatio: 4 / 3,
    geologyTag: 'MONOLITHIC CAVEA',
  },
  {
    id: 'failure-specular-mirror',
    title: 'Specular Water & Mirror Reflection',
    subtitle: 'Flat obsidian reflecting basin mirroring sunlit alpine peaks upside-down across a planar aperture',
    category: 'failure-case',
    imageUrl: '/specimens/failure-specular-mirror.png',
    aspectRatio: 4 / 3,
    geologyTag: 'FRESNEL MIRROR PLANE',
    failureAnalysis: {
      phenomenon: 'Fresnel Specular Virtual Image & Multi-Bounce Ray Folding',
      monocularPriorBug:
        'Single-bounce Lambertian training priors map reflected high-contrast mountain radiance directly onto surface depth, conflating virtual optical path length (d_mirror + d_peak) with physical relief.',
      expectedGeometry:
        'Strictly planar horizontal liquid/obsidian mirror surface (Z = const across interior basin) bounded by a low-relief machined basalt coping frame.',
      observedHallucination:
        'Depth Anything V2 punches an inverted kilometric alpine cavity through the flat mirror plane, displacing virtual reflected snow ridges and sky gradients as deep bathymetric trenches.',
    },
  },
  {
    id: 'failure-escher-isometric',
    title: 'Escher / Isometric Ambiguous Linework',
    subtitle: 'Orthographic Penrose continuous staircase & bistable Necker hypercubes without shading gradients',
    category: 'failure-case',
    imageUrl: '/specimens/failure-escher-isometric.png',
    aspectRatio: 4 / 3,
    geologyTag: 'ORTHOGRAPHIC PARADOX',
    failureAnalysis: {
      phenomenon: 'Orthographic Null-Space Projection & Bistable Necker Convexity',
      monocularPriorBug:
        'Zero perspective convergence (focal length -> infinity) and unshaded uniform-luminance linework remove scale-from-foreshortening cues, forcing ViT global attention onto arbitrary convex/concave priors.',
      expectedGeometry:
        '2D archival technical ink drawing on a flat drafting sheet (Z = 0) encoding a non-conservative cyclic Penrose stair loop (closed-loop integral of dZ != 0) and reversible Necker cubes.',
      observedHallucination:
        'Network imposes a spurious tabletop depth ramp, collapses bistable wireframe Necker vertices into arbitrary local ridges, and introduces a vertical shear tear across the impossible stair loop.',
    },
  },
];

const ACCEPTED_MIME_TYPES = new Set([
  'image/jpeg',
  'image/jpg',
  'image/png',
  'image/webp',
]);

function formatUploadTitle(rawName: string): string {
  const withoutExt = rawName.replace(/\.[^.]+$/, '').trim();
  const cleaned = withoutExt.replace(/[_-]+/g, ' ').replace(/\s+/g, ' ').trim();
  if (!cleaned) {
    return 'Uploaded Field Specimen';
  }
  return cleaned.length > 44 ? `${cleaned.slice(0, 41)}...` : cleaned;
}

function detectFormatTag(file: File): string {
  const mime = file.type.toLowerCase();
  if (mime.includes('png')) return 'PNG';
  if (mime.includes('webp')) return 'WEBP';
  if (mime.includes('jpeg') || mime.includes('jpg')) return 'JPEG';
  const extMatch = /\.([a-z0-9]+)$/i.exec(file.name);
  return extMatch ? extMatch[1].toUpperCase() : 'RASTER';
}

export async function createUploadedSpecimen(file: File): Promise<SpecimenItem> {
  const hasValidMime = ACCEPTED_MIME_TYPES.has(file.type.toLowerCase()) || file.type.startsWith('image/');
  const hasValidExt = /\.(jpe?g|png|webp)$/i.test(file.name);

  if (!hasValidMime && !hasValidExt) {
    throw new Error('Unsupported specimen format. Upload a JPG, PNG, or WebP raster image.');
  }

  const objectUrl = URL.createObjectURL(file);

  try {
    const { width, height } = await new Promise<{ width: number; height: number }>((resolve, reject) => {
      const img = new Image();
      img.decoding = 'async';
      img.onload = () => {
        const w = img.naturalWidth || img.width;
        const h = img.naturalHeight || img.height;
        if (w <= 0 || h <= 0) {
          reject(new Error('Decoded image reported invalid zero dimensions.'));
          return;
        }
        resolve({ width: w, height: h });
      };
      img.onerror = () => {
        reject(new Error(`Browser failed to decode image "${file.name}".`));
      };
      img.src = objectUrl;
    });

    const rawAspect = width / height;
    const aspectRatio = Number.isFinite(rawAspect) && rawAspect > 0 ? rawAspect : 4 / 3;
    const formatTag = detectFormatTag(file);

    return {
      id: `upload-${Date.now()}`,
      title: formatUploadTitle(file.name),
      subtitle: `${width}x${height}px · ${formatTag} Same-Origin Local Specimen`,
      category: 'flagship',
      imageUrl: objectUrl,
      aspectRatio,
      geologyTag: 'USER SPECIMEN',
    };
  } catch (err) {
    URL.revokeObjectURL(objectUrl);
    throw err;
  }
}
