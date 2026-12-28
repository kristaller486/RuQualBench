export interface AxisLabelInput {
  id: string;
  tx: number;
  w: number;
  text: string;
}

export interface AxisLabelPlaced extends AxisLabelInput {
  lx: number;
  row: number;
}

export interface AxisLabelLayout {
  rows: number;
  placed: AxisLabelPlaced[];
}

/**
 * 1D-раскладка подписей вдоль горизонтальной оси:
 * сначала пытается уместить все подписи в 1 строку мягким раздвижением,
 * а при высокой плотности распределяет пересекающиеся по 2–3 строкам.
 */
export function layoutAxisLabels(
  items: AxisLabelInput[],
  width: number,
  padL: number,
  padR: number,
  minGap: number
): AxisLabelLayout {
  if (items.length === 0) return { rows: 1, placed: [] };

  const edgePad = 6;

  function solveRow(subset: AxisLabelInput[]) {
    const arr = subset.map((it) => ({
      ...it,
      lx: Math.max(
        Math.min(padL, edgePad) + it.w / 2,
        Math.min(width - Math.min(padR, edgePad) - it.w / 2, it.tx)
      ),
    }));

    for (let iter = 0; iter < 50; iter++) {
      let moved = false;
      for (let i = 0; i < arr.length - 1; i++) {
        const a = arr[i];
        const b = arr[i + 1];
        const need = (a.w + b.w) / 2 + minGap;
        const dist = b.lx - a.lx;
        if (dist < need) {
          const push = (need - dist) / 2;
          a.lx -= push;
          b.lx += push;
          moved = true;
        }
      }
      for (let i = 0; i < arr.length; i++) {
        const lo = edgePad + arr[i].w / 2;
        const hi = width - edgePad - arr[i].w / 2;
        if (arr[i].lx < lo) arr[i].lx = lo;
        if (arr[i].lx > hi) arr[i].lx = hi;
      }
      if (!moved) break;
    }

    for (let i = 1; i < arr.length; i++) {
      const need = arr[i - 1].lx + (arr[i - 1].w + arr[i].w) / 2 + minGap;
      if (arr[i].lx < need) arr[i].lx = need;
    }
    const last = arr[arr.length - 1];
    const overflowR = last.lx + last.w / 2 - (width - edgePad);
    if (overflowR > 0) {
      last.lx -= overflowR;
      for (let i = arr.length - 2; i >= 0; i--) {
        const limit = arr[i + 1].lx - (arr[i].w + arr[i + 1].w) / 2 - minGap;
        if (arr[i].lx > limit) arr[i].lx = limit;
      }
    }

    const fits =
      arr[0].lx - arr[0].w / 2 >= edgePad - 2 &&
      arr.every((it, idx) => {
        if (idx === 0) return true;
        const prev = arr[idx - 1];
        return it.lx - prev.lx >= (prev.w + it.w) / 2 + minGap - 1;
      });
    const maxShift = Math.max(...arr.map((it) => Math.abs(it.lx - it.tx)));
    return { arr, fits, maxShift };
  }

  const single = solveRow(items);
  if (single.fits && single.maxShift <= 54) {
    return {
      rows: 1,
      placed: single.arr.map((it) => ({ ...it, row: 0 })),
    };
  }

  const rowRight: number[] = [];
  const rowBuckets: AxisLabelInput[][] = [];

  for (const it of items) {
    const clampedX = Math.max(
      edgePad + it.w / 2,
      Math.min(width - edgePad - it.w / 2, it.tx)
    );
    let chosen = -1;
    for (let r = 0; r < rowRight.length; r++) {
      if (clampedX - it.w / 2 >= rowRight[r] + minGap) {
        chosen = r;
        break;
      }
    }
    if (chosen === -1) {
      chosen =
        rowRight.length < 3
          ? rowRight.length
          : rowRight.indexOf(Math.min(...rowRight));
      if (chosen === rowRight.length) {
        rowRight.push(-Infinity);
        rowBuckets.push([]);
      }
    }
    rowBuckets[chosen].push(it);
    rowRight[chosen] = Math.max(rowRight[chosen], clampedX + it.w / 2);
  }

  const placed: AxisLabelPlaced[] = [];
  rowBuckets.forEach((bucket, rowIdx) => {
    const solved = solveRow(bucket);
    for (const it of solved.arr) {
      placed.push({ ...it, row: rowIdx });
    }
  });
  return { rows: rowBuckets.length, placed };
}
