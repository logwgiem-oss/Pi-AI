#define PY_SSIZE_T_CLEAN
#include <Python.h>
#include <stdint.h>
#include <string.h>
#include <math.h>
static uint16_t rd16(const unsigned char*p){return (uint16_t)p[0]|((uint16_t)p[1]<<8);}
static float hf(uint16_t h){unsigned s=h>>15,e=(h>>10)&31,m=h&1023;float x;if(!e)x=m?ldexpf((float)m,-24):0;else if(e==31)x=m?NAN:INFINITY;else x=ldexpf(1.0f+(float)m/1024.0f,(int)e-15);return s?-x:x;}
static PyObject* linear(PyObject*self,PyObject*args){
 Py_buffer buf;PyObject*seq;int rows,cols,type;
 if(!PyArg_ParseTuple(args,"y*Oiii",&buf,&seq,&rows,&cols,&type))return NULL;
 PyObject*fast=PySequence_Fast(seq,"vector must be a sequence");if(!fast){PyBuffer_Release(&buf);return NULL;}
 int block=1,bs=0;
 if(type==0)bs=4;else if(type==1||type==30)bs=2;else if(type==2){block=32;bs=18;}else if(type==3){block=32;bs=20;}else if(type==8){block=32;bs=34;}else{PyErr_SetString(PyExc_ValueError,"unsupported native tensor type");goto err;}
 if(rows<0||cols<0||cols%block||PySequence_Fast_GET_SIZE(fast)!=cols||(Py_ssize_t)buf.len!=(Py_ssize_t)rows*(cols/block)*bs){PyErr_SetString(PyExc_ValueError,"invalid tensor dimensions or payload size");goto err;}
 double*v=PyMem_Malloc((size_t)cols*sizeof(double));if(!v){PyErr_NoMemory();goto err;}
 for(int j=0;j<cols;j++){v[j]=PyFloat_AsDouble(PySequence_Fast_GET_ITEM(fast,j));if(PyErr_Occurred()){PyMem_Free(v);goto err;}}
 PyObject*out=PyList_New(rows);if(!out){PyMem_Free(v);goto err;}
 const unsigned char*p=buf.buf;
 for(int r=0;r<rows;r++){double sum=0;
  if(type==0||type==1||type==30){for(int j=0;j<cols;j++){float w;if(type==0)memcpy(&w,p+((Py_ssize_t)r*cols+j)*4,4);else if(type==1)w=hf(rd16(p+((Py_ssize_t)r*cols+j)*2));else{uint32_t z=(uint32_t)rd16(p+((Py_ssize_t)r*cols+j)*2)<<16;memcpy(&w,&z,4);}sum+=(double)w*v[j];}}
  else{Py_ssize_t rb=(Py_ssize_t)r*(cols/block)*bs;for(int b=0;b<cols/block;b++){const unsigned char*q=p+rb+(Py_ssize_t)b*bs;float d=hf(rd16(q)),m=0;const unsigned char*qs;
    if(type==2)qs=q+2;else if(type==3){m=hf(rd16(q+2));qs=q+4;}else qs=q+2;
    if(type==8){for(int i=0;i<32;i++)sum+=(double)(d*(int8_t)qs[i])*v[b*32+i];}
    else if(type==10){
      const unsigned char*sc=q; const unsigned char*qq=q+16;
      float dk=hf(rd16(q+80)),dm=hf(rd16(q+82));
      for(int half=0;half<2;half++)for(int lane=0;lane<32;lane++){
        unsigned char packed=qq[half*32+lane];
        for(int plane=0;plane<4;plane++){
          int group=half*8+plane*2+(lane/16);
          float ds=dk*(sc[group]&15), mn=dm*(sc[group]>>4);
          int quant=(packed>>(2*plane))&3;
          int index=half*128+plane*32+lane;
          sum+=(double)(ds*quant-mn)*v[b*256+index];
        }
      }
    } else if(type==12){
      const unsigned char*meta=q+4; const unsigned char*qq=q+16;
      int scales[8],mins[8];
      for(int j=0;j<4;j++){scales[j]=meta[j]&63;mins[j]=meta[j+4]&63;}
      for(int j=4;j<8;j++){scales[j]=(meta[j+4]&15)|((meta[j-4]>>6)<<4);mins[j]=(meta[j+4]>>4)|((meta[j]>>6)<<4);}
      float dk=hf(rd16(q)),dm=hf(rd16(q+2));
      for(int group=0;group<4;group++)for(int half=0;half<2;half++){
        float ds=dk*scales[group*2+half],mn=dm*mins[group*2+half];
        for(int i=0;i<32;i++){
          int quant=half?(qq[group*32+i]>>4):(qq[group*32+i]&15);
          sum+=(double)(ds*quant-mn)*v[b*256+group*64+half*32+i];
        }
      }
    } else for(int i=0;i<16;i++){int lo=qs[i]&15,hi=qs[i]>>4;if(type==2){sum+=(double)(d*(lo-8))*v[b*32+i];sum+=(double)(d*(hi-8))*v[b*32+i+16];}else{sum+=(double)(d*lo+m)*v[b*32+i];sum+=(double)(d*hi+m)*v[b*32+i+16];}}
  }}
  PyList_SET_ITEM(out,r,PyFloat_FromDouble(sum));
 }
 PyMem_Free(v);Py_DECREF(fast);PyBuffer_Release(&buf);return out;
err:Py_DECREF(fast);PyBuffer_Release(&buf);return NULL;
}
static PyMethodDef methods[]={{"linear",linear,METH_VARARGS,"PiAI native GGUF matrix-vector kernel."},{NULL,NULL,0,NULL}};
static struct PyModuleDef mod={PyModuleDef_HEAD_INIT,"_cpu","PiAI native CPU kernels",-1,methods};
PyMODINIT_FUNC PyInit__cpu(void){return PyModule_Create(&mod);}
