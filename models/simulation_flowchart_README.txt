Option A (Recommended, no Graphviz needed):

  python generate_flowchart.py

This writes:
  models\simulation_flowchart.png

Option B (Graphviz):

  dot -Tpng models\simulation_flowchart.dot -o models\simulation_flowchart.png

If 'dot' is not found on Windows:
  - Install Graphviz (graphviz.org)
  - Ensure Graphviz\bin is on PATH
