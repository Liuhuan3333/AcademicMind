import xml.etree.ElementTree as ET

tree = ET.parse("./working_dir/graph_chunk_entity_relation.graphml")
root = tree.getroot()

nodes = [elem for elem in root.iter() if elem.tag.endswith("node")]
edges = [elem for elem in root.iter() if elem.tag.endswith("edge")]

# 打印前20个实体的ID
print("=== 前20个实体 ===")
for node in nodes[:20]:
    print(f"  {node.attrib.get('id', '未知')}")

# 打印前20个关系
print("\n=== 前20个关系 ===")
for edge in edges[:20]:
    source = edge.attrib.get("source", "?")
    target = edge.attrib.get("target", "?")
    print(f"  {source}  →  {target}")