from torch import nn

from anytree import Node, RenderTree
from itertools import groupby

def print_tree(model: nn.Module,
    max_depth: int | None = None,
    show_leaves: bool = False,
    padding: int = 8,
    collapse: int | None = 3,
):
    assert collapse is None or collapse >= 2, "collapse must be None or >= 2"

    # Pass 1: one node per module
    root = Node(type(model).__name__)
    path_to_node = {(): root}
    for path, mod in model.named_modules():
        if not path:
            continue
        parts = path.split(".")

        name = type(mod).__name__
        if not parts[-1].isdigit():
            name = f"{parts[-1]}: {name}"
        path_to_node[tuple(parts)] = Node(name, parent=path_to_node[tuple(parts[:-1])])

    # Pass 2: attach parameters as leaves, roll counts up the ancestor chain
    for path, p in model.named_parameters():
        parts = path.split(".")
        node = path_to_node[tuple(parts[:-1])]
        if show_leaves:
            shape_str = ", ".join(str(s) for s in p.shape)
            chd = Node(f"{parts[-1]}[{shape_str}]" if shape_str else parts[-1], parent=node)
            chd.count = p.numel()
        while node is not None:
            node.count = getattr(node, "count", 0) + p.numel()
            node = node.parent

    # Pass 3: collapse repeated nodes
    node_fingerprint = lambda n: (
        n.name,
        getattr(n, "count", 0),
        len(n.children))
    for parent in list(root.descendants):  # snapshot: we mutate below
        children = list(parent.children)
        for _, group in groupby(children, node_fingerprint):
            nodes = list(group)
            cnt = len(nodes)
            if collapse is None or cnt < collapse: continue
            nodes[0].mult = cnt
            nodes[1].dots = True
            nodes[1].children = []
            for extra in nodes[2:]:
                extra.parent = None

    max1 = 0
    max2 = 0
    lines = []
    for pre, fill, node in RenderTree(root, maxlevel=max_depth):
        if hasattr(node, "dots"):
            col1 = f"{pre}..."
            col2 = ""
        else:
            col1 = f"{pre}{node.name}"
            col2 = f"{node.count:,}" if hasattr(node, "count") else ""
        col3 = ""
        if hasattr(node, "mult"):
            col1 += f" (x{node.mult:,})"
            col3 = f" ({node.count * node.mult:,})"
        max1 = max(max1, len(col1))
        max2 = max(max2, len(col2))
        lines.append((col1, col2, col3))

    max1 += padding
    for col1, col2, col3 in lines:
        print(f"{col1:<{max1}}{col2:>{max2}}{col3}".rstrip())
