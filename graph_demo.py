"""Compare one question in isolation and with other rows in the same batch."""
import argparse
from pathlib import Path
import tempfile

from batching import BatchEncoder
from isolate import isolate
from query import TITLES
from routing import dataset


def main():
    p=argparse.ArgumentParser()
    p.add_argument('question',nargs='?')
    p.add_argument('others',nargs='*')
    p.add_argument('--models',type=Path,default=Path('../TraceFAQ/edge_models'))
    p.add_argument('--fixed',type=Path,default=Path('graph_models/fixed.onnx'))
    args=p.parse_args()
    if not args.fixed.is_file():
        p.error('Generate fixed.onnx with python quant_graph.py')
    group=[q for q,_ in dataset('test')[16:24]]
    if args.others:
        if len(args.others)>7:
            p.error('At most seven companion questions')
        group=[args.question]+args.others
        index=0
    else:
        index=5
        if args.question:
            group[index]=args.question
    print('目标问题',group[index])
    print('同批其他输入',group[:index]+group[index+1:])
    with tempfile.TemporaryDirectory() as folder:
        root=Path(folder)
        (root/'tokenizer.json').symlink_to((args.models/'tokenizer.json').resolve())
        (root/'int8.onnx').symlink_to(args.fixed.resolve())
        for name,path in [('动态 INT8',args.models),('固定参数 INT8',root)]:
            print(name)
            results=isolate(BatchEncoder(path),group,index)
            for key,row in results.items():
                idx=row['prediction']
                print(f"  {key:7} {row['score']:.5f}",TITLES[idx] if idx>=0 else '拒绝')


if __name__=='__main__':
    main()
