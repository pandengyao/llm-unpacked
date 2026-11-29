<script lang="ts">
  let { label, data, tone = '', edit, rowNames = [], columnNames = [], digits = 3 }: {
    label: string;
    data: number[][];
    tone?: string;
    edit?: (row: number, column: number, value: number) => void;
    rowNames?: string[];
    columnNames?: string[];
    digits?: number;
  } = $props();
  const shape = $derived(data.length + ' × ' + (data[0]?.length ?? 0));
  const number = (value: number) => value === -Infinity ? '−∞' : String(Number(value.toFixed(digits)));
</script>

<div class="lab-matrix" data-tone={tone}>
  <div class="lab-matrix-head"><strong>{label}</strong><span class="shape">{shape}</span></div>
  <div class="lab-overflow" role="region" aria-label={label + '矩阵'} tabindex="0">
    <table class="matrix-table" aria-label={label + ' · ' + shape}>
      {#if columnNames.length}
        <thead><tr>{#if rowNames.length}<td></td>{/if}{#each columnNames as name}<th scope="col">{name}</th>{/each}</tr></thead>
      {/if}
      <tbody>
        {#each data as row, r}
          <tr>
            {#if rowNames.length}<th scope="row">{rowNames[r]}</th>{/if}
            {#each row as value, c}
              <td class:masked={value === -Infinity} style:--cell-fill={tone === 'weight' ? Math.max(0, value) * 26 + '%' : '0%'}>
                {#if edit}
                  <input type="number" min="-20" max="20" step="0.1" {value} aria-label={label + ' 第 ' + (r + 1) + ' 行第 ' + (c + 1) + ' 列'}
                    oninput={(event) => {
                      const n = event.currentTarget.valueAsNumber;
                      if (Number.isFinite(n)) edit?.(r, c, Math.max(-20, Math.min(20, n)));
                    }}
                    onblur={(event) => { event.currentTarget.value = String(value); }} />
                {:else}
                  {number(value)}
                {/if}
              </td>
            {/each}
          </tr>
        {/each}
      </tbody>
    </table>
  </div>
</div>
