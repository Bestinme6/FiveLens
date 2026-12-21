"""Local Tk image inspector. No server or upload."""
import tkinter as tk
from tkinter import ttk,filedialog,messagebox
from pathlib import Path
import torch
from PIL import Image, ImageTk
from predict import read_image,Engine

def main():
    torch.set_num_threads(4)
    root=tk.Tk()
    root.title('FiveLens  本地图像实验')
    root.geometry('780x484')
    out=Path('runs/classroom')
    models={n:Engine(out,Path('assets'),n) for n in ['KD','AT']}
    path=tk.StringVar(value=str(sorted((out/'examples').glob('*.png'))[0]))
    mode=tk.StringVar(value='AT');rule=tk.StringVar(value='MCM')
    result=tk.StringVar()
    def run():
        try:
            x=read_image(path.get())
            img=Image.fromarray(x[0].permute(1,2,0).numpy()).resize((288,288),Image.Resampling.NEAREST)
            photo=ImageTk.PhotoImage(img)
            preview.configure(image=photo);preview.image=photo
            v=models[mode.get()].predict(x,rule.get())
            result.set(f"闭集预测　{v['closed_class']}\n拒识判定　{v['decision']}\n分数 {v['score']:.6f}   阈值 {v['threshold']:.6f}")
            for i,(n,p) in enumerate(v['distribution'].items()):
                bars[i]['value']=p*100
                labels[i].configure(text=f'{n}   {p:.1%}')
        except Exception as exc:messagebox.showerror('无法预测',str(exc))
    def choose():
        f=filedialog.askopenfilename(initialdir=str(out/'examples'),filetypes=[('Images','*.png *.jpg *.jpeg *.bmp *.webp')])
        if f:path.set(f);run()
    top=ttk.Frame(root,padding=16);top.pack(fill='x')
    for var,values in [(mode,['KD','AT']),(rule,['MCM','MSP','Negative'])]:
        box=ttk.Combobox(top,values=values,width=12,textvariable=var,state='readonly')
        box.pack(side='left',padx=6);box.bind('<<ComboboxSelected>>',lambda _:run())
    ttk.Button(top,text='选择本地图片',command=choose).pack(side='left',padx=10)
    ttk.Label(root,textvariable=path,wraplength=720).pack()
    preview=ttk.Label(root);preview.pack(side='left',padx=25)
    panel=ttk.Frame(root,padding=14);panel.pack(side='left')
    ttk.Label(panel,textvariable=result,font=('Microsoft YaHei',12)).grid(row=0,column=0,columnspan=2,pady=12)
    bars=[];labels=[]
    for i in range(6):
        label=ttk.Label(panel,width=15);label.grid(row=i+1,column=0,pady=4)
        bar=ttk.Progressbar(panel,length=215);bar.grid(row=i+1,column=1)
        labels.append(label);bars.append(bar)
    ttk.Label(panel,text='图像缩放到 32 × 32。仅供课程实验使用。').grid(row=7,column=0,columnspan=2,pady=12)
    run();root.mainloop()
if __name__=='__main__':main()
