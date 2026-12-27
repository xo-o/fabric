const canvas = new fabric.Canvas(canvasEl, {
  backgroundColor: '#f5f5f5',
});

//   import { AligningGuidelines } from '@fabricjs/aligning-guidelines';
//   // or: import { AligningGuidelines } from 'fabric/extensions';
//
// In this editor it is pre-imported for you as `extensions.AligningGuidelines`.
const { AligningGuidelines } = extensions;

const guidelines = new AligningGuidelines(canvas, {
  margin: 8,
  width: 1,
  color: '#ef4444',
});

const rect1 = new fabric.Rect({
  left: 140,
  top: 130,
  width: 140,
  height: 100,
  rx: 8,
  ry: 8,
  fill: '#3b82f6',
  originX: 'center',
  originY: 'center',
});

const rect2 = new fabric.Rect({
  left: 560,
  top: 300,
  width: 120,
  height: 120,
  rx: 8,
  ry: 8,
  fill: '#10b981',
  originX: 'center',
  originY: 'center',
});

const text = new fabric.IText('Drag me to align', {
  left: 380,
  top: 130,
  fontSize: 28,
  fontFamily: 'sans-serif',
  fill: '#1e293b',
  originX: 'center',
  originY: 'center',
});

canvas.add(rect1, rect2, text);

fabric.FabricImage.fromURL('/assets/dragon.jpg').then((img) => {
  img.set({
    left: 220,
    top: 300,
    scaleX: 0.12,
    scaleY: 0.12,
    originX: 'center',
    originY: 'center',
  });
  canvas.add(img);
  canvas.setActiveObject(rect1);
});

canvas.setActiveObject(rect1);
