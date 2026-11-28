// 站点导航：顶部三个入口（模型结构 / 热门模型 / 工程实现），每个入口有自己的左侧目录。
// 同一个组件可以同时出现在几个入口里（例如 MLA 在“模型结构 · 注意力”，也在 DeepSeek-V3 的模型页里）。
import { parts } from './parts';
import { models, archGroups } from './models';
import { structureFamilies, systemsFamilies, type Family } from './catalog';

export type SectionId = 'structure' | 'models' | 'systems';

export interface NavItem { id: string; label: string; href: string }
export interface NavGroup { id: string; title: string; icon: string; question?: string; items: NavItem[]; sub?: Family['sub'] }
export interface Section { id: SectionId; label: string; href: string; tagline: string; groups: NavGroup[] }

const part = (id: string): NavItem => {
  const p = parts.find((x) => x.id === id);
  if (!p) throw new Error(`nav: unknown part ${id}`);
  return { id, label: p.name, href: `${id}/` };
};
const fromFamily = (f: Family): NavGroup => ({ id: f.id, title: f.title, icon: f.icon, question: f.question, items: f.items.map(part), sub: f.sub });

export const sections: Section[] = [
  {
    id: 'structure',
    label: '模型结构',
    href: 'structure/',
    tagline: '一串 token（可以先当成词）进去，下一个 token 出来，中间每一步为什么这样设计',
    groups: structureFamilies.map(fromFamily),
  },
  {
    id: 'models',
    label: '热门模型',
    href: 'models/',
    tagline: '把真实模型拆开，看它们各自选了哪些组件、为什么',
    groups: archGroups.map((g) => ({ id: g.id, title: g.title, icon: 'Box', items: models.filter((m) => m.arch === g.id).map((m) => ({ id: m.id, label: m.name, href: `models/${m.id}/` })) })),
  },
  {
    id: 'systems',
    label: '工程实现',
    href: 'systems/',
    tagline: '同一个模型，怎么让成千上万个请求跑得又快又省',
    groups: systemsFamilies.map(fromFamily),
  },
];

// 每个组件页属于哪个入口：用来高亮顶部标签和显示对应的左侧目录
export function sectionOf(id: string): SectionId {
  for (const s of sections) if (s.groups.some((g) => g.items.some((i) => i.id === id))) return s.id;
  return 'structure';
}

// 所有组件都要出现在某个入口里，漏掉的在构建时报错
const listed = new Set(sections.filter((s) => s.id !== 'models').flatMap((s) => s.groups.flatMap((g) => g.items.map((i) => i.id))));
const missing = parts.filter((p) => !listed.has(p.id)).map((p) => p.id);
if (missing.length) throw new Error(`nav: parts not in any section: ${missing.join(', ')}`);

// 上一个 / 下一个：按左侧目录的顺序，在同一个入口里前后相邻的两页（跨组也接着走）
export function neighbors(section: SectionId, id: string): { prev?: NavItem & { group: string }; next?: NavItem & { group: string } } {
  const sec = sections.find((x) => x.id === section);
  if (!sec) return {};
  const flat = sec.groups.flatMap((g) => g.items.map((i) => ({ ...i, group: g.title })));
  const i = flat.findIndex((x) => x.id === id);
  if (i < 0) return {};
  return { prev: flat[i - 1], next: flat[i + 1] };
}
