import fs from 'node:fs';
import path from 'node:path';
import { createRequire } from 'node:module';
import { defineConfig, type Plugin } from 'vite';
import react from '@vitejs/plugin-react';

function resolveLucideEsmEntry(): string | null {
  const cwdCandidate = path.resolve(
    process.cwd(),
    'node_modules/lucide-react/dist/esm/lucide-react.js'
  );
  if (fs.existsSync(cwdCandidate)) {
    return cwdCandidate;
  }
  try {
    const req = createRequire(import.meta.url);
    const cjsEntry = req.resolve('lucide-react');
    const esmCandidate = path.resolve(
      path.dirname(cjsEntry),
      '../esm/lucide-react.js'
    );
    return fs.existsSync(esmCandidate) ? esmCandidate : null;
  } catch {
    return null;
  }
}

function buildLucideIconMap(): Map<string, string> {
  const map = new Map<string, string>();
  const entryPath = resolveLucideEsmEntry();
  if (!entryPath) {
    return map;
  }

  const content = fs.readFileSync(entryPath, 'utf8');
  const exportRe = /export\s*\{([^}]+)\}\s*from\s*['"]\.\/([^'"]+)['"]/g;
  let match: RegExpExecArray | null;
  while ((match = exportRe.exec(content)) !== null) {
    const clauseList = match[1];
    const relModule = match[2];
    const modulePath = `lucide-react/dist/esm/${relModule}`;
    for (const part of clauseList.split(',')) {
      const trimmed = part.trim();
      if (!trimmed) continue;
      const asMatch = /^default\s+as\s+([A-Za-z0-9_$]+)$/.exec(trimmed);
      if (asMatch) {
        map.set(asMatch[1], modulePath);
      }
    }
  }
  return map;
}

function lucideDirectImportsPlugin(): Plugin {
  const iconMap = buildLucideIconMap();
  return {
    name: 'stratalens-lucide-direct-imports',
    enforce: 'pre',
    transform(code, id) {
      if (
        iconMap.size === 0 ||
        id.includes('node_modules') ||
        !(/\.[jt]sx?$/.test(id)) ||
        !code.includes('lucide-react')
      ) {
        return null;
      }

      let mutated = false;
      const importRe = /import\s*\{([^{}]+)\}\s*from\s*['"]lucide-react['"]\s*;?/g;
      const nextCode = code.replace(importRe, (fullMatch, specifiersBlock: string) => {
        const directLines: string[] = [];
        const fallbackSpecs: string[] = [];

        for (const rawSpec of specifiersBlock.split(',')) {
          const spec = rawSpec.trim();
          if (!spec || spec.startsWith('type ')) {
            continue;
          }
          const aliasParts = spec.split(/\s+as\s+/);
          const importedName = aliasParts[0]?.trim();
          const localName = (aliasParts[1] ?? aliasParts[0])?.trim();
          if (!importedName || !localName) continue;

          const target = iconMap.get(importedName);
          if (target) {
            directLines.push(`import ${localName} from '${target}';`);
          } else {
            fallbackSpecs.push(spec);
          }
        }

        if (directLines.length === 0) {
          return fullMatch;
        }
        mutated = true;
        if (fallbackSpecs.length > 0) {
          directLines.push(`import { ${fallbackSpecs.join(', ')} } from 'lucide-react';`);
        }
        return directLines.join('\n');
      });

      return mutated ? { code: nextCode, map: null } : null;
    },
  };
}

export default defineConfig({
  plugins: [lucideDirectImportsPlugin(), react()],
  worker: {
    format: 'es',
  },
  optimizeDeps: {
    exclude: ['@huggingface/transformers'],
  },
  build: {
    target: 'esnext',
    reportCompressedSize: false,
    chunkSizeWarningLimit: 1000,
    rollupOptions: {
      output: {
        manualChunks: {
          three: ['three'],
        },
      },
    },
  },
});
