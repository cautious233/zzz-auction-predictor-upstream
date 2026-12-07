function collectClueLines(cl, categories, Q) {
  const readings = new Map();
  for (const raw of cl.raw_texts || []) {
    const text = raw.normalize("NFKC").replace(/其其平均/g, "其平均");
    const key = text.replace(/(\d),(?=\d{3}(?:\D|$))/g, "$1").replaceAll("服饰日用", "日用服饰");
    if (!readings.has(key)) readings.set(key, text);
  }
  const texts = [...readings.keys()];
  const numericEnding = text => Number(text.match(/为(\d+(?:\.\d+)?)(?:件|格)?$/)?.[1]);
  const lines = new Set(readings.values());
  const add = (label, value) => {
    if (value != null) lines.add(label + value);
  };
  if (!texts.some(t => /^(盲盒内|所有)藏品的总(数量|件数)为/.test(t) && numericEnding(t) === cl.total_items)) add("全箱总件数 ", cl.total_items);
  if (cl.highest_quality != null && !texts.some(t => /^(最高品质|最高稀有度)/.test(t) && t.includes(Q[cl.highest_quality]))) add("最高品质 ", Q[cl.highest_quality]);
  add("最高品质占格 ", cl.highest_quality_cells);
  for (const value of cl.largest_item_values || []) {
    if (!texts.some(t => /^随机1件占格最多(?:的)?藏品的价值为/.test(t) &&
        Number(t.split("为").pop().replace(/[.,]/g, "")) === value)) {
      lines.add("随机1件占格最多藏品的价值为" + value.toLocaleString("zh-CN"));
    }
  }
  for (const q of cl.exhausted_qualities || []) {
    const covered = texts.some(t => /(?:显示|揭示)(?:所有|全部)?([CBASZ级、,和与及/]+)级/.exec(t)?.[1].includes(Q[q]));
    if (!covered) lines.add(Q[q] + " 级藏品已全部揭示");
  }
  for (const c of cl.exhausted_categories || []) {
    const covered = texts.some(t => t.includes(categories[c]) && (
      /(?:已揭示|显示).*?(?:全部|所有).*?藏品/.test(t) ||
      (/^(?:显示|揭示)/.test(t) && t.includes(categories[c] + "类藏品的") && t.includes("轮廓"))
    ));
    if (!covered) lines.add(categories[c] + "已全部揭示");
  }
  const groups = [
    [cl.by_quality, key => Q[key] + " 级", key => "所有" + Q[key] + "级藏品"],
    [cl.by_category, key => categories[key] || key, key => categories[key] + "类藏品"],
    [cl.by_cell_size, key => key + " 格藏品", key => "占格恰好为" + key + "格的藏品"]
  ];
  const fields = {count:/总(?:数量|件数)为/,total_cells:/总占格数为/,total_value:/总价值为/,avg_value:/平均单[价件价值]*为/};
  for (const [group, name, subject] of groups) {
    for (const [key, row] of Object.entries(group || {})) {
      const parts = [];
      for (const [field, label] of [["count","件数"],["total_cells","占格"],["total_value","总价"],["avg_value","均价"]]) {
        if (row[field] == null) continue;
        const covered = texts.some(t => t.includes(subject(key)) && fields[field].test(t) &&
          numericEnding(t) === row[field]);
        const absent = group === cl.by_quality && row[field] === 0 && ["count", "total_cells"].includes(field) &&
          texts.some(t => ["不含", "没有", "不存在"].some(prefix => t === prefix + Q[key] + "级"));
        if (!covered && !absent) parts.push(label + " " + row[field].toLocaleString("zh-CN"));
      }
      if (parts.length) lines.add(name(key) + " · " + parts.join("，"));
    }
  }
  return [...lines];
}
