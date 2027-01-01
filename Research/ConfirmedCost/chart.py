"""Write the public comparison chart to stdout after checking the aggregate."""
from pathlib import Path
import runpy


HERE = Path(__file__).resolve().parent
a = runpy.run_path(str(HERE / 'audit.py'))


def chart(d):
    a['audit'](d)
    svg = ['<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 904 342" role="img" aria-labelledby="title desc">',
           '<title id="title">The original staged control finished sooner in both orders</title>',
           '<desc id="desc">Four timed windows on an M5 Pro. Relay took 421 and 405 milliseconds. '
           'Controls took 241 and 232 milliseconds. Down, gate and up accounted for most extra waiting.</desc>',
           '<rect width="904" height="342" rx="16" fill="#f6f8fa"/>',
           '<g font-family="system-ui, sans-serif" fill="#172538" font-size="14">']
    def txt(x, y, content, extra=''):
        svg.append(f'<text x="{x}" y="{y}" {extra}>{content}</text>')
    txt(26, 34, 'Time per two-layer window', 'font-size="20" font-weight="700"')
    txt(878, 33, 'M5 Pro   /   milliseconds', 'text-anchor="end"')
    cols = ['#245370', '#16847c', '#c7d3dc']
    for left, fill, label in zip((26, 212, 434), cols, ('Down wait', 'Gate and up wait', 'All other time')):
        svg.append(f'<rect x="{left}" y="55" width="14" height="14" fill="{fill}"/>')
        txt(left+21, 67, label)
    for i in range(5):
        left = 174 + i*143
        svg.append(f'<path d="M{left} 97V298" stroke="#d8e1e9"/>')
        txt(left, 321, 100*i, 'text-anchor="middle"')
    for row, y in zip(d['windows'], (101, 148, 219, 266)):
        n = row['index']+1
        arm = 'Control' if row['path']=='control' else 'Relay'
        txt(26, y+20, f'{n}   {arm}', 'font-weight="600"')
        w = row['wait_by_block_ns']
        left = 174.0
        total = row['elapsed_ns']
        for ns, fill in zip([w['down'], w['gate_up'], total-w['down']-w['gate_up']], cols):
            width = 1.43*ns/1e6
            svg.append(f'<rect x="{left:.3f}" y="{y}" width="{width:.3f}" height="30" fill="{fill}"/>')
            left += width
        txt(round(left+10), y+20, f'{total/1e6:.2f}', 'font-weight="700"')
    svg.extend(['<path d="M26 198H878" stroke="#c7d3dc"/>', '</g>', '</svg>'])
    return '\n'.join(svg)


if __name__ == '__main__':
    print(chart(a['read'](HERE / 'observed.json', a['PIN'])))
