"""Several small synthetic Areas (S3DIS layout) for testing the stage-2 notebook end to end."""
import sys, os
sys.path.insert(0, os.path.dirname(__file__))
import make_synthetic_room as m

root = sys.argv[1] if len(sys.argv) > 1 else "tests/data_areas"
specs = [("Area_1", 0, 6.0, 4.6, 3.0, 0), ("Area_2", 1, 5.2, 4.0, 2.9, 15), ("Area_3", 2, 7.0, 5.0, 3.2, -20),
         ("Area_4", 3, 5.6, 4.4, 3.0, 40), ("Area_5", 4, 6.4, 4.8, 3.1, 8), ("Area_5", 5, 5.0, 4.2, 2.8, -33),
         ("Area_6", 6, 6.6, 4.2, 3.0, 70)]
for k, (area, seed, lx, ly, h, rot) in enumerate(specs):
    m.main(root, area=area, room=f"office_{k+1}", seed=seed, lx=lx, ly=ly, h=h, rot_deg=rot)
